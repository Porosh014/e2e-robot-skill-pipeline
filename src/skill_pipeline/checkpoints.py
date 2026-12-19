"""Save and load trained policies. Used by training (save), evaluation and deployment (load).

    save_checkpoint(out, step, ...)   write policy + pre/post-processors in lerobot-train's folder layout
    load_policy(checkpoint, device)   checkpoint folder -> policy + the pre/post-processing it was trained with
    run_dir / run_and_step / run_demos   where a checkpoint belongs: its run folder, names, training demos

Folder layout (the same as lerobot-train, so ACTPolicy.from_pretrained(...) loads it too):

    <run>/checkpoints/<step>/pretrained_model/    weights, config, normalisation statistics
    <run>/checkpoints/last -> <step>              symlink to the newest checkpoint
"""

from __future__ import annotations

import json
from pathlib import Path

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


def save_checkpoint(out: Path, step: int, policy, preprocessor, postprocessor) -> Path:
    """Save one training checkpoint and point <out>/checkpoints/last at it.

    Args:
        out            the run folder, e.g. outputs/train_libero/act_object_butter_alldemos_seed0
        step           training step; becomes the folder name, zero-padded (030000)
        policy         the network: weights + config.json
        preprocessor   normalisation statistics (and for SmolVLA the tokenizer settings) used on inputs
        postprocessor  the statistics used to turn predicted actions back into robot units

    Returns the pretrained_model folder, the path evaluation and export take as --checkpoint.
    """
    path = out / "checkpoints" / f"{step:06d}" / "pretrained_model"
    policy.save_pretrained(path)
    preprocessor.save_pretrained(path)
    postprocessor.save_pretrained(path)

    # "last" is a relative symlink, so the run folder can be moved without breaking it
    last = out / "checkpoints" / "last"
    last.unlink(missing_ok=True)
    last.symlink_to(f"{step:06d}", target_is_directory=True)
    return path


def run_dir(checkpoint: Path) -> Path:
    """The run folder a checkpoint belongs to: <run>/checkpoints/<step>/pretrained_model -> <run>."""
    return Path(checkpoint).resolve().parents[2]


def run_and_step(checkpoint: Path) -> tuple[str, str]:
    """The run's folder name and the checkpoint's step, e.g. ("act_object_butter_alldemos_seed0", "030000").
    Output folders of evaluation and deployment are named after these two."""
    checkpoint = Path(checkpoint).resolve()
    return checkpoint.parents[2].name, checkpoint.parent.name


def run_demos(checkpoint: Path) -> list[int]:
    """The demo (episode) ids the checkpoint's run was trained on, as saved in <run>/run.json."""
    return json.loads((run_dir(checkpoint) / "run.json").read_text())["episodes"]


def load_policy(checkpoint: Path, device: str, n_action_steps: int | None = None,
                temporal_ensemble_coeff: float | None = None):
    """Load any LeRobot policy (ACT or SmolVLA) together with the processors saved next to it.

    Args:
        checkpoint               a .../pretrained_model folder; its config.json says which policy it is
        device                   "cuda" or "cpu"; the policy and the pre-processor's output go there
        n_action_steps           actions executed per prediction; None keeps the saved value
        temporal_ensemble_coeff  ACT only: average overlapping chunks with this weight; None = off

    The last two change only how the trained network is USED at run time, not its weights, so they can be
    set without retraining. Temporal ensembling exists only in ACT; asking for it on another policy is an
    error, not silently ignored.

    Returns (policy in eval mode, preprocessor, postprocessor).
    """
    config = PreTrainedConfig.from_pretrained(checkpoint)

    # execution settings: override the saved config before the policy is built from it
    if temporal_ensemble_coeff is not None:
        if not hasattr(config, "temporal_ensemble_coeff"):
            raise ValueError(f"{config.type} has no temporal ensembling; use n_action_steps instead")
        config.temporal_ensemble_coeff = temporal_ensemble_coeff
        config.n_action_steps = 1      # ensembling needs a fresh prediction every step
    elif n_action_steps is not None:
        config.n_action_steps = n_action_steps

    # the policy class comes from the config's "type" (act -> ACTPolicy, smolvla -> SmolVLAPolicy)
    policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config)
    policy.to(device).eval()

    # the processors read their normalisation statistics from the same folder; the pre-processor also
    # moves every input to `device`
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}})
    return policy, preprocessor, postprocessor
