"""Save and load trained policies. Used by training (save), evaluation and deployment (load).

    save_checkpoint(out, step, ...)   write policy + pre/post-processors in lerobot-train's folder layout
    load_policy(checkpoint, device)   checkpoint folder -> policy + the pre/post-processing it was trained with

Folder layout (the same as lerobot-train, so ACTPolicy.from_pretrained(...) loads it too):

    <run>/checkpoints/<step>/pretrained_model/    weights, config, normalisation statistics
    <run>/checkpoints/last -> <step>              symlink to the newest checkpoint
"""

from __future__ import annotations

from pathlib import Path

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


def save_checkpoint(out: Path, step: int, policy, preprocessor, postprocessor) -> Path:
    path = out / "checkpoints" / f"{step:06d}" / "pretrained_model"
    policy.save_pretrained(path)
    preprocessor.save_pretrained(path)
    postprocessor.save_pretrained(path)
    last = out / "checkpoints" / "last"
    last.unlink(missing_ok=True)
    last.symlink_to(f"{step:06d}", target_is_directory=True)
    return path


def load_policy(checkpoint: Path, device: str, n_action_steps: int | None = None,
                temporal_ensemble_coeff: float | None = None):
    """Load any LeRobot policy (ACT, SmolVLA) with the processors saved next to it.

    n_action_steps / temporal_ensemble_coeff change only how the trained network is USED (how many of
    its predicted actions are executed before predicting again), so they can be set without retraining.
    Temporal ensembling exists only in ACT; asking for it on another policy is an error, not a no-op.
    """
    config = PreTrainedConfig.from_pretrained(checkpoint)
    if temporal_ensemble_coeff is not None and not hasattr(config, "temporal_ensemble_coeff"):
        raise ValueError(f"{config.type} has no temporal ensembling; use n_action_steps instead")
    if temporal_ensemble_coeff is not None:
        config.temporal_ensemble_coeff = temporal_ensemble_coeff
        config.n_action_steps = 1  # ensembling needs a fresh prediction every step
    elif n_action_steps is not None:
        config.n_action_steps = n_action_steps
    policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config)
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}})
    return policy, preprocessor, postprocessor
