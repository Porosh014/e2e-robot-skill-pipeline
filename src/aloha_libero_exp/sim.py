"""The LIBERO simulator: build a task's scene, vary it, and turn its observations into policy input.

    make_env(task)              one simulator for one experiment task (suite + sim id from tasks.py)
    reset(env, variation, ...)  start an episode: pick the starting layout, optionally move an object
    to_policy_input(obs, text)  simulator observation -> the exact format the dataset had

Observation chain (the same steps lerobot-eval uses, so the policy sees what it was trained on):

    simulator obs                 images upside down (robosuite renders them flipped), nested robot_state
      ──preprocess_observation──► tensors with LeRobot key names
      ──LiberoProcessorStep─────► images rotated 180°, state = [hand xyz, hand axis-angle, 2 fingers] (8,)
                                  = exactly the layout of lerobot/libero's observation.state
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from dataclasses import dataclass  # noqa: E402

import numpy as np  # noqa: E402
from lerobot.envs.libero import LiberoEnv, get_libero_dummy_action  # noqa: E402
from lerobot.envs.utils import preprocess_observation  # noqa: E402
from lerobot.processor.env_processor import LiberoProcessorStep  # noqa: E402

from aloha_libero_exp.tasks import Task  # noqa: E402

_LIBERO_STEP = LiberoProcessorStep()


class NoAutoResetLiberoEnv(LiberoEnv):
    """LeRobot's LiberoEnv, minus one behaviour: it resets itself as soon as a task succeeds.

    That is convenient for batched training-time evals, but here it would destroy the evidence: after
    success we want to read where the object ended up, and the auto-reset would already have moved
    everything back to a new starting layout. Everything else is unchanged.
    """

    def step(self, action: np.ndarray):
        raw_obs, reward, done, info = self._env.step(action)
        is_success = bool(self._env.check_success())
        info.update({"task": self.task, "task_id": self.task_id, "is_success": is_success})
        return self._format_raw_obs(raw_obs), reward, done or is_success, False, info


def make_env(task: Task, random_layout: bool = False, episode_length: int | None = None) -> NoAutoResetLiberoEnv:
    """One simulator for one task.

    random_layout=False  each episode starts from one of LIBERO's 50 fixed starting layouts per task (the
                         standard benchmark protocol; results comparable with papers)
    random_layout=True   object positions are freshly sampled from the task's allowed regions every reset
    """
    from libero.libero import benchmark  # slow import, and it needs ~/.libero/config.yaml

    suite = benchmark.get_benchmark_dict()[task.suite]()
    return NoAutoResetLiberoEnv(suite, task.sim_id, task.suite, episode_length=episode_length,
                                obs_type="pixels_agent_pos", init_states=not random_layout)


# ----------------------------------------------------------------------------- scene variation
@dataclass
class Variation:
    """How to change the scene from the standard benchmark setup. All zero/off = standard protocol."""

    random_layout: bool = False   # sample object positions instead of using the 50 fixed layouts
    layout_offset: int = 0        # episode i uses fixed layout (layout_offset + i) % 50
    object_shift: float = 0.0     # move one object by up to this many metres in x and y after reset
    shift_object: str | None = None  # which object; None = the task's main object (e.g. cream_cheese_1)
    action_noise: float = 0.0     # std of Gaussian noise added to every action (robustness test)
    settle_steps: int = 10        # no-op steps after moving an object, so it lands and stops moving


def main_object(env: LiberoEnv) -> str:
    """The object the task is about: the first entry of LIBERO's obj_of_interest list, e.g.
    ['cream_cheese_1', 'basket_1'] -> cream_cheese_1. For tasks with two objects to move
    (['alphabet_soup_1', 'cream_cheese_1', 'basket_1']) only the first one is tracked."""
    return env._env.env.obj_of_interest[0]


def destination_object(env: LiberoEnv) -> str | None:
    """Where the object should end up: the LAST entry of obj_of_interest. It can be a loose object
    (basket_1, plate_1), a fixed one (flat_stove_1) or a region on one (flat_stove_1_cook_region)."""
    ooi = env._env.env.obj_of_interest
    return ooi[-1] if len(ooi) > 1 else None


def has_free_joint(env: LiberoEnv, name: str) -> bool:
    """True for loose objects (bowl, box, basket); False for fixed furniture and regions."""
    return f"{name}_joint0" in env._env.env.sim.model.joint_names


def object_position(env: LiberoEnv, name: str) -> np.ndarray:
    """World position (x, y, z) of an object or region.

    loose object     its free joint            e.g. butter_1 -> butter_1_joint0
    region           the site with that name   e.g. flat_stove_1_cook_region
    fixed object     its main body             e.g. flat_stove_1 -> flat_stove_1_main
    """
    sim = env._env.env.sim
    if has_free_joint(env, name):
        return sim.data.get_joint_qpos(f"{name}_joint0")[:3].copy()
    if name in sim.model.site_names:
        return sim.data.get_site_xpos(name).copy()
    if f"{name}_main" in sim.model.body_names:
        return sim.data.get_body_xpos(f"{name}_main").copy()
    raise ValueError(f"cannot locate {name!r}: no free joint, site or body with that name")


def _shift_object(env: LiberoEnv, name: str, dx: float, dy: float) -> None:
    if not has_free_joint(env, name):
        raise ValueError(f"{name!r} is fixed in the scene (furniture or a region) and cannot be shifted; "
                         f"choose a loose object with --shift-object")
    sim = env._env.env.sim
    joint = f"{name}_joint0"
    qpos = sim.data.get_joint_qpos(joint).copy()
    qpos[0] += dx
    qpos[1] += dy
    sim.data.set_joint_qpos(joint, qpos)
    sim.data.set_joint_qvel(joint, np.zeros(6))
    sim.forward()


def reset(env: NoAutoResetLiberoEnv, variation: Variation, episode: int, seed: int,
          rng: np.random.Generator) -> tuple[dict, dict]:
    """Start one episode. Returns the first observation and a record of what was done to the scene."""
    layout = None
    if not variation.random_layout:
        layout = (variation.layout_offset + episode) % 50
        env.init_state_id = layout  # LiberoEnv applies this fixed layout in reset()
    obs, _ = env.reset(seed=seed)

    shifted = variation.shift_object or main_object(env)
    dx = dy = 0.0
    if variation.object_shift > 0:
        dx, dy = rng.uniform(-variation.object_shift, variation.object_shift, size=2)
        _shift_object(env, shifted, dx, dy)
        for _ in range(variation.settle_steps):
            obs, *_ = env.step(get_libero_dummy_action())
    record = dict(layout="random" if layout is None else layout, shifted_object=shifted if dx or dy else "",
                  shift_dx=round(float(dx), 4), shift_dy=round(float(dy), 4))
    return obs, record


# ----------------------------------------------------------------------------- observations
def to_policy_input(obs: dict, instruction: str) -> dict:
    """Simulator observation -> policy input: batch of 1, LeRobot keys, flipped images, 8-d state, text."""
    batched = {
        "pixels": {k: v[None] for k, v in obs["pixels"].items()},
        "robot_state": {g: {k: np.asarray(v)[None] for k, v in d.items()} for g, d in obs["robot_state"].items()},
    }
    out = _LIBERO_STEP.observation(preprocess_observation(batched))
    out["task"] = [instruction]  # ACT ignores it; SmolVLA reads it
    return out


def upright_frame(obs: dict) -> np.ndarray:
    """Scene and wrist camera side by side, rotated upright like the policy sees them (for videos)."""
    return np.concatenate([obs["pixels"]["image"][::-1, ::-1], obs["pixels"]["image2"][::-1, ::-1]], axis=1)


def hand_position(obs: dict) -> np.ndarray:
    return np.asarray(obs["robot_state"]["eef"]["pos"], dtype=np.float64)
