"""The training config file: read it, check every key, turn its policy section into a LeRobot config.

All settings come from a JSON file (e.g. configs/libero/act_specialist.json) with three sections:
    experiment   which demos: tasks, demos per task, seed
    train        how to train: steps, batch size, gradient clipping, logging, output folder
    policy       the model: "type" ("act" or "smolvla") plus every setting you are allowed to choose
The code adds no defaults of its own: a missing or unknown key stops the run with an error.

    ACT       one specialist per task, trained from scratch, so the file sets the whole architecture
    SmolVLA   one generalist for several tasks, fine-tuned from a pretrained model (policy.pretrained_path). Its architecture (VLM,
              action expert, image size, tokenizer) is fixed by those weights and read from the
              pretrained config; the file sets only what can change without retraining from zero:
              chunk, execution, which parts train, optimizer and learning-rate schedule.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, fields
from pathlib import Path

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.policies.act.configuration_act import ACTConfig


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


# The keys the JSON's "policy" section must set, per policy type (besides "type" itself). Config fields
# not listed are not choices: input/output features (read from the dataset), device (from "train"),
# Hub / PEFT / AMP plumbing, and for SmolVLA the architecture of the pretrained weights.
POLICY_KEYS = {
    "act": [
        "chunk_size", "n_action_steps", "temporal_ensemble_coeff", "n_obs_steps", "normalization_mapping",
        "vision_backbone", "pretrained_backbone_weights", "replace_final_stride_with_dilation",
        "dim_model", "n_heads", "dim_feedforward", "feedforward_activation", "n_encoder_layers",
        "n_decoder_layers", "pre_norm", "dropout", "use_vae", "latent_dim", "n_vae_encoder_layers",
        "kl_weight", "optimizer_lr", "optimizer_lr_backbone", "optimizer_weight_decay",
    ],
    "smolvla": [
        "pretrained_path", "chunk_size", "n_action_steps", "n_obs_steps", "normalization_mapping",
        "freeze_vision_encoder", "train_expert_only", "train_state_proj", "num_steps",
        "optimizer_lr", "optimizer_betas", "optimizer_eps", "optimizer_weight_decay",
        "scheduler_warmup_steps", "scheduler_decay_steps", "scheduler_decay_lr",
    ],
}


@dataclass
class RunConfig:
    experiment: ExperimentSection
    train: TrainSection
    policy: dict          # the JSON "policy" section, turned into a LeRobot config by policy_config()
    source: dict          # the whole file after overrides, saved with the run

    @property
    def policy_type(self) -> str:
        return self.policy["type"]

    @property
    def out_dir(self) -> Path:
        if self.train.out_dir:
            return Path(self.train.out_dir)
        n = "all" if self.experiment.n_demos is None else self.experiment.n_demos
        chunk = self.policy["chunk_size"]
        tasks = self.experiment.tasks
        name = tasks[0] if len(tasks) == 1 else f"{len(tasks)}tasks"  # a generalist: smolvla_8tasks_...
        return Path(f"outputs/train_libero/{self.policy_type}_{name}_{n}demos_chunk{chunk}_seed{self.experiment.seed}")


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
    if pol.get("type") not in POLICY_KEYS:
        raise ValueError(f"config section 'policy': 'type' must be one of {sorted(POLICY_KEYS)}, got {pol.get('type')!r}")
    _check_keys("policy", pol, ["type", *POLICY_KEYS[pol["type"]]])
    if pol["type"] == "smolvla" and len(exp["tasks"]) < 2:
        raise ValueError("SmolVLA is trained as a generalist on several tasks (the per-task specialists are ACT); "
                         f"got experiment.tasks = {exp['tasks']}")
    if pol["n_action_steps"] > pol["chunk_size"]:
        raise ValueError(f"policy.n_action_steps ({pol['n_action_steps']}) must be <= chunk_size ({pol['chunk_size']})")
    return RunConfig(ExperimentSection(**exp), TrainSection(**trn), pol, copy.deepcopy(raw))


def _norm_map(p: dict) -> dict:
    return {k: NormalizationMode(v) for k, v in p["normalization_mapping"].items()}


def act_config(cfg: RunConfig) -> ACTConfig:
    """Build LeRobot's ACTConfig from the JSON "policy" section. ACTConfig still exists, because
    LeRobot's ACTPolicy is built from it, but every model value in it now comes from your file."""
    p = {k: v for k, v in cfg.policy.items() if k != "type"}
    p["normalization_mapping"] = _norm_map(p)
    return ACTConfig(**p, device=cfg.train.device, push_to_hub=False)


def smolvla_config(cfg: RunConfig):
    """SmolVLAConfig = the pretrained model's config (its architecture) + the choices from your file.

    input_features / output_features are emptied on purpose: the pretrained config lists the cameras and
    state/action sizes of the robots IT was trained on (camera1-3, 6-d). They are refilled from the
    LIBERO dataset in skill_pipeline.train.smolvla, so the model reads our two cameras, 8-d state and
    7-d action under their own names. SmolVLA pads state and action to 32 numbers internally, so the
    pretrained weights fit any size up to 32.
    """
    p = {k: v for k, v in cfg.policy.items() if k != "type"}
    base = p.pop("pretrained_path")
    config = PreTrainedConfig.from_pretrained(base)
    if config.type != "smolvla":
        raise ValueError(f"{base} is a {config.type!r} model, not smolvla")
    p["normalization_mapping"] = _norm_map(p)
    p["optimizer_betas"] = tuple(p["optimizer_betas"])
    for k, v in p.items():
        setattr(config, k, v)
    config.optimizer_grad_clip_norm = cfg.train.grad_clip_norm  # one source of truth: train.grad_clip_norm
    config.pretrained_path = base
    config.input_features, config.output_features = {}, {}
    config.device, config.push_to_hub = cfg.train.device, False
    return config


def policy_config(cfg: RunConfig):
    return {"act": act_config, "smolvla": smolvla_config}[cfg.policy_type](cfg)
