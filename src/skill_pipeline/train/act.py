"""Train ACT on LIBERO demos with a training loop you can read top to bottom.

Settings come from the JSON config file, read and checked by skill_pipeline.train.config.

The pipeline, one training step:

    DataLoader ──► batch (raw)       images [0,1], state, chunk of future actions, pad mask, task text
               ──► preprocessor      to GPU, normalise state / actions / images with dataset mean & std
               ──► policy.forward    ACT predicts the chunk; returns loss = L1 + kl_weight * KL
               ──► loss.backward     gradients for all weights
               ──► clip_grad_norm    cap the gradient size (one bad batch can't wreck the model)
               ──► optimizer.step    AdamW nudges the weights

Every piece is the one lerobot-train uses (make_policy, make_pre_post_processors, ACT's optimizer
parameter groups), so a model from this loop behaves like one from lerobot-train.

Checkpoints use lerobot-train's folder layout (skill_pipeline.checkpoints), so
ACTPolicy.from_pretrained(...) loads them.
"""

from __future__ import annotations

import json
import time
from itertools import cycle
from pathlib import Path

import torch
from lerobot.policies.factory import make_policy, make_pre_post_processors
from torch.utils.tensorboard import SummaryWriter

from skill_pipeline.checkpoints import save_checkpoint
from skill_pipeline.data.libero import LiberoData
from skill_pipeline.data.torch_dataset import episodes_for, make_dataset
from skill_pipeline.tasks import get_task
from skill_pipeline.train.config import RunConfig, act_config
from skill_pipeline.utils import unique_dir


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
