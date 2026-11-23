"""Train ACT on LIBERO demos with a training loop you can read top to bottom.

All settings come from a JSON file (e.g. configs/libero/act_specialist.json) with three sections:
    experiment   which demos: tasks, demos per task, seed
    train        how to train: steps, batch size, gradient clipping, logging, output folder
    policy       the ACT model itself: every architecture, loss and optimizer setting
The code adds no defaults of its own: a missing or unknown key stops the run with an error.

The pipeline, one training step:

    DataLoader ──► batch (raw)       images [0,1], state, chunk of future actions, pad mask, task text
               ──► preprocessor      to GPU, normalise state / actions / images with dataset mean & std
               ──► policy.forward    ACT predicts the chunk; returns loss = L1 + kl_weight * KL
               ──► loss.backward     gradients for all weights
               ──► clip_grad_norm    cap the gradient size (one bad batch can't wreck the model)
               ──► optimizer.step    AdamW nudges the weights

Every piece is the one lerobot-train uses (make_policy, make_pre_post_processors, ACT's optimizer
parameter groups), so a model from this loop behaves like one from lerobot-train.

Checkpoints use lerobot-train's folder layout, so ACTPolicy.from_pretrained(...) loads them.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, fields
from itertools import cycle
from pathlib import Path

import torch
from lerobot.configs.types import NormalizationMode
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors
from torch.utils.tensorboard import SummaryWriter

from aloha_libero_exp.data import LiberoData
from aloha_libero_exp.dataset import episodes_for, make_dataset
from aloha_libero_exp.tasks import get_task
from aloha_libero_exp.utils import unique_dir


# ----------------------------------------------------------------------------- the config file
@dataclass
class ExperimentSection:
    tasks: list[str]
    n_demos: int | None
    seed: int


@dataclass
class TrainSection:
    steps: int
    batch_size: int
    num_workers: int
    grad_clip_norm: float
    log_every: int
    save_every: int
    out_dir: str | None
    device: str


# ACTConfig fields the JSON's "policy" section must set: every model setting. The remaining ACTConfig
# fields are not model choices and are filled in by the code: input/output features (read from the
# dataset by make_policy), device (from "train"), and Hugging Face Hub / PEFT / AMP plumbing.
POLICY_KEYS = [
    "chunk_size", "n_action_steps", "temporal_ensemble_coeff", "n_obs_steps", "normalization_mapping",
    "vision_backbone", "pretrained_backbone_weights", "replace_final_stride_with_dilation",
    "dim_model", "n_heads", "dim_feedforward", "feedforward_activation", "n_encoder_layers",
    "n_decoder_layers", "pre_norm", "dropout", "use_vae", "latent_dim", "n_vae_encoder_layers",
    "kl_weight", "optimizer_lr", "optimizer_lr_backbone", "optimizer_weight_decay",
]


@dataclass
class RunConfig:
    experiment: ExperimentSection
    train: TrainSection
    policy: dict          # the JSON "policy" section, turned into an ACTConfig by act_config()
    source: dict          # the whole file after overrides, saved with the run

    @property
    def out_dir(self) -> Path:
        if self.train.out_dir:
            return Path(self.train.out_dir)
        n = "all" if self.experiment.n_demos is None else self.experiment.n_demos
        chunk = self.policy["chunk_size"]
        return Path(f"outputs/train_libero/act_{'+'.join(self.experiment.tasks)}_{n}demos"
                    f"_chunk{chunk}_seed{self.experiment.seed}")


def _strip_comments(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _check_keys(section: str, given: dict, expected: list[str]) -> None:
    missing, unknown = set(expected) - set(given), set(given) - set(expected)
    if missing or unknown:
        raise ValueError(f"config section '{section}': missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")


def load_config(path: Path, overrides: dict | None = None) -> RunConfig:
    """Read the JSON file, apply command-line overrides like {"train.steps": 300}, check every key."""
    raw = json.loads(Path(path).read_text())
    for dotted, value in (overrides or {}).items():
        section, key = dotted.split(".")
        raw[section][key] = value
    exp, trn, pol = (_strip_comments(raw[s]) for s in ("experiment", "train", "policy"))
    _check_keys("experiment", exp, [f.name for f in fields(ExperimentSection)])
    _check_keys("train", trn, [f.name for f in fields(TrainSection)])
    _check_keys("policy", pol, POLICY_KEYS)
    return RunConfig(ExperimentSection(**exp), TrainSection(**trn), pol, copy.deepcopy(raw))


def act_config(cfg: RunConfig) -> ACTConfig:
    """Build LeRobot's ACTConfig from the JSON "policy" section. ACTConfig still exists, because
    LeRobot's ACTPolicy is built from it, but every model value in it now comes from your file."""
    p = dict(cfg.policy)
    p["normalization_mapping"] = {k: NormalizationMode(v) for k, v in p["normalization_mapping"].items()}
    return ACTConfig(**p, device=cfg.train.device, push_to_hub=False)


# ----------------------------------------------------------------------------- building blocks
def build(cfg: RunConfig):
    """Everything the loop needs: data, model, processors, optimizer."""
    torch.manual_seed(cfg.experiment.seed)
    policy_cfg = act_config(cfg)

    data = LiberoData()
    tasks = [get_task(k) for k in cfg.experiment.tasks]
    episodes = episodes_for(data, tasks, cfg.experiment.n_demos, cfg.experiment.seed)
    # The dataset's action chunk must match the model's chunk_size: one setting, read from the file.
    dataset = make_dataset(episodes, chunk_size=policy_cfg.chunk_size, fps=data.fps)

    # make_policy reads the dataset's features (2 cameras, 8-d state, 7-d action) and sizes the
    # network's input and output layers to match. This is why one ACT class fits ALOHA and LIBERO.
    policy = make_policy(policy_cfg, ds_meta=dataset.meta)

    # The preprocessor normalises with the dataset's mean and std. Note: these statistics are computed
    # over the WHOLE lerobot/libero dataset (all 40 tasks), exactly as lerobot-train does.
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg, dataset_stats=dataset.meta.stats)

    # AdamW over ACT's two parameter groups: the ResNet backbone (optimizer_lr_backbone) and the rest.
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=policy_cfg.optimizer_lr,
                                  weight_decay=policy_cfg.optimizer_weight_decay)

    t = cfg.train
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=t.batch_size, shuffle=True, num_workers=t.num_workers,
        pin_memory=t.device == "cuda", drop_last=True, persistent_workers=t.num_workers > 0)
    return dict(data=data, episodes=episodes, dataset=dataset, policy=policy,
                preprocessor=preprocessor, postprocessor=postprocessor, optimizer=optimizer, loader=loader)


def save_checkpoint(out: Path, step: int, policy, preprocessor, postprocessor) -> Path:
    path = out / "checkpoints" / f"{step:06d}" / "pretrained_model"
    policy.save_pretrained(path)
    preprocessor.save_pretrained(path)
    postprocessor.save_pretrained(path)
    last = out / "checkpoints" / "last"
    last.unlink(missing_ok=True)
    last.symlink_to(f"{step:06d}", target_is_directory=True)
    return path


# ----------------------------------------------------------------------------- the loop
def train(cfg: RunConfig) -> Path:
    out, t = unique_dir(cfg.out_dir), cfg.train  # an existing folder is never overwritten
    out.mkdir(parents=True)
    print(f"output folder: {out}")
    b = build(cfg)
    policy, preprocessor, optimizer = b["policy"], b["preprocessor"], b["optimizer"]

    n_params = sum(p.numel() for p in policy.parameters())
    print(f"tasks {cfg.experiment.tasks}, {len(b['episodes'])} demos, {len(b['dataset']):,} samples, "
          f"{n_params / 1e6:.1f}M parameters, {t.steps:,} steps of batch {t.batch_size} "
          f"= {t.steps * t.batch_size / len(b['dataset']):.1f} passes over the data")
    # The exact config used (after overrides) and the exact demos, so any result can be traced back.
    (out / "config_used.json").write_text(json.dumps(cfg.source, indent=2))
    (out / "run.json").write_text(json.dumps(
        dict(episodes=b["episodes"], dataset_revision=b["data"].revision), indent=2))

    writer = SummaryWriter(out / "tensorboard")
    policy.train()
    batches = cycle(b["loader"])  # an endless stream of batches; we count steps, not epochs
    t_last = time.perf_counter()

    for step in range(1, t.steps + 1):
        batch = preprocessor(next(batches))
        loss, parts = policy.forward(batch)           # parts: {"l1_loss": ..., "kld_loss": ...}
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=t.grad_clip_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % t.log_every == 0 or step == 1:
            dt = time.perf_counter() - t_last
            t_last = time.perf_counter()
            rate = (t.log_every if step > 1 else 1) / dt
            scalars = dict(loss=loss.item(), l1=parts["l1_loss"], kl=parts.get("kld_loss", 0.0),
                           grad_norm=grad_norm.item(), steps_per_s=rate)
            for k, v in scalars.items():
                writer.add_scalar(f"train/{k}", v, step)
            eta = (t.steps - step) / rate / 60
            print(f"step {step:6d}  loss {scalars['loss']:.4f}  L1 {scalars['l1']:.4f}  KL {scalars['kl']:.4f}  "
                  f"grad {scalars['grad_norm']:6.2f}  {rate:5.1f} steps/s  ETA {eta:5.1f} min")

        if step % t.save_every == 0 or step == t.steps:
            path = save_checkpoint(out, step, policy, preprocessor, b["postprocessor"])
            print(f"           saved {path}")

    writer.close()
    return out / "checkpoints" / "last" / "pretrained_model"
