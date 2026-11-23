"""Run a trained policy in the LIBERO simulator and measure what happened.

    load_policy(checkpoint)      checkpoint folder -> policy + the pre/post-processing it was trained with
    run_episode(...)             one episode: observe -> policy -> action -> simulator, with statistics
    wilson_interval(k, n)        95% confidence interval for a success rate

The simulator only says pass/fail. To learn HOW an episode failed, run_episode also tracks the main
object and the hand, and derives a rough failure stage:

    never_reached    the hand never got within REACH_M of the object
    not_lifted       the hand got close, but the object never rose LIFT_M above where it started
    not_placed       the object was lifted, but it did not end up where the task wanted it
    success          LIBERO's goal check passed (e.g. cream cheese inside the basket region)

These thresholds are heuristics for diagnosis, not part of the benchmark. The success rate itself
comes only from LIBERO's own check.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from aloha_libero_exp import sim

REACH_M = 0.05   # hand within 5 cm of the object's centre counts as "reached"
LIFT_M = 0.03    # object 3 cm above its starting height counts as "lifted"


def load_policy(checkpoint: Path, device: str, n_action_steps: int | None = None,
                temporal_ensemble_coeff: float | None = None):
    """Load any LeRobot policy (ACT now, SmolVLA later) with the processors saved next to it.

    n_action_steps / temporal_ensemble_coeff change only how the trained network is USED (how many of
    its predicted actions are executed before predicting again), so they can be set without retraining.
    """
    config = PreTrainedConfig.from_pretrained(checkpoint)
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


@dataclass
class EpisodeResult:
    episode: int
    seed: int
    success: bool = False
    steps: int = 0
    failure_stage: str = ""
    scene: dict = field(default_factory=dict)     # layout id and object shift, from sim.reset
    stats: dict = field(default_factory=dict)     # object / hand measurements
    wall_s: float = 0.0
    frames: list = field(default_factory=list)    # upright scene|wrist images, if recorded

    def row(self) -> dict:
        """One CSV row."""
        return dict(episode=self.episode, seed=self.seed, success=int(self.success), steps=self.steps,
                    failure_stage=self.failure_stage, **self.scene, **self.stats, wall_s=round(self.wall_s, 2),
                    steps_per_s=round(self.steps / self.wall_s, 1) if self.wall_s else 0)


def run_episode(env, policy, preprocessor, postprocessor, variation: sim.Variation, episode: int, seed: int,
                instruction: str, record: bool, rng: np.random.Generator) -> EpisodeResult:
    t0 = time.perf_counter()
    res = EpisodeResult(episode=episode, seed=seed)
    obs, res.scene = sim.reset(env, variation, episode, seed, rng)
    policy.reset()  # empty ACT's queue of planned actions

    obj = sim.main_object(env)
    dest = sim.destination_object(env)
    obj_start = sim.object_position(env, obj)
    max_lift, min_reach, grip_closes, prev_grip = 0.0, np.inf, 0, -1.0

    for t in range(env._max_episode_steps):
        if record:
            res.frames.append(sim.upright_frame(obs))
        batch = preprocessor(sim.to_policy_input(obs, instruction))
        with torch.inference_mode():
            action = policy.select_action(batch)
        action = postprocessor(action).squeeze(0).cpu().numpy()
        if variation.action_noise > 0:
            action[:6] += rng.normal(0, variation.action_noise, size=6)   # noise on motion, not gripper
            action = np.clip(action, -1.0, 1.0)

        obs, _, terminated, _, info = env.step(action)
        res.steps = t + 1

        # measurements for the failure stage
        pos = sim.object_position(env, obj)
        max_lift = max(max_lift, pos[2] - obj_start[2])
        min_reach = min(min_reach, float(np.linalg.norm(sim.hand_position(obs) - pos)))
        if action[6] > 0 >= prev_grip:
            grip_closes += 1
        prev_grip = action[6]

        if terminated:
            res.success = bool(info["is_success"])
            break
    if record:
        res.frames.append(sim.upright_frame(obs))

    obj_end = sim.object_position(env, obj)
    res.stats = dict(
        object=obj,
        obj_start_x=round(float(obj_start[0]), 4), obj_start_y=round(float(obj_start[1]), 4),
        obj_end_x=round(float(obj_end[0]), 4), obj_end_y=round(float(obj_end[1]), 4),
        obj_end_z=round(float(obj_end[2]), 4),
        obj_max_lift_m=round(max_lift, 4),
        hand_min_dist_m=round(min_reach, 4),
        gripper_close_count=grip_closes,
        obj_to_dest_xy_m=round(float(np.linalg.norm(obj_end[:2] - sim.object_position(env, dest)[:2])), 4)
        if dest else "",
    )
    res.failure_stage = ("success" if res.success else "never_reached" if min_reach > REACH_M
                         else "not_lifted" if max_lift < LIFT_M else "not_placed")
    res.wall_s = time.perf_counter() - t0
    return res


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% range for the true success rate after `successes` out of `n` episodes."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half
