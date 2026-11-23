"""The training config file: read it, check every key, turn its policy section into an ACTConfig.

All settings come from a JSON file (e.g. configs/libero/act_specialist.json) with three sections:
    experiment   which demos: tasks, demos per task, seed
    train        how to train: steps, batch size, gradient clipping, logging, output folder
    policy       the ACT model itself: every architecture, loss and optimizer setting
The code adds no defaults of its own: a missing or unknown key stops the run with an error.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, fields
from pathlib import Path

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
