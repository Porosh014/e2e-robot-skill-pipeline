"""Parse lerobot/libero for the experiment and save which demos each training run will use.

    python scripts/data/parse_libero.py

Steps (each prints what it found):
    1. load the dataset's numbers (no video) into a frame table and an episode table
    2. check the 8 experiment tasks: both ids, and that our id mapping matches the LIBERO simulator
    3. look inside one demo: the arrays a model is trained on
    4. build the nested 10 / 25 / all demo subsets per task
    5. write outputs/data/libero_splits.json, which the training step reads
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
from skill_pipeline.data.libero import LiberoData  # noqa: E402
from skill_pipeline.tasks import EXPERIMENT_TASKS  # noqa: E402

SUBSET_SIZES = [10, 25, None]  # None = all demos of the task
OUT = Path("outputs/data/libero_splits.json")


def check_against_simulator() -> dict[tuple[str, int], str]:
    """Ask LIBERO itself which instruction each (suite, sim id) has, to verify our mapping."""
    from libero.libero import benchmark  # imported here: slow, and only needed for this check
    suites = benchmark.get_benchmark_dict()
    return {(t.suite, t.sim_id): suites[t.suite]().get_task(t.sim_id).language for t in EXPERIMENT_TASKS}


def main():
    print("1. loading the dataset's numbers ...")
    data = LiberoData()
    print(f"   frame table:   {len(data.frames):,} rows (one per moment), columns {list(data.frames.columns)}")
    print(f"   episode table: {len(data.episodes):,} rows (one per demo), columns {list(data.episodes.columns)}")
    print(f"   dataset revision {data.revision[:12]}, {data.fps:.0f} fps")

    print("\n2. the experiment's tasks")
    sim_language = check_against_simulator()
    print(f"   {'key':22s} {'suite':15s} {'sim id':>6s} {'data idx':>8s} {'demos':>5s} {'length s':>13s}  instruction")
    for t in EXPERIMENT_TASKS:
        eps = data.episodes_of(t)
        text = data.instructions[t.task_index]
        assert text == sim_language[(t.suite, t.sim_id)], f"{t.key}: dataset and simulator disagree"
        print(f"   {t.key:22s} {t.suite:15s} {t.sim_id:6d} {t.task_index:8d} {len(eps):5d} "
              f"{eps.seconds.mean():6.1f} ± {eps.seconds.std():4.1f}  {text}")
    print("   ✓ for every task, the dataset's instruction equals the simulator's instruction")

    t = EXPERIMENT_TASKS[4]
    ep = data.episode(int(data.episodes_of(t).index[0]))
    print(f"\n3. inside one demo: episode {ep.episode_index} of {t.key} (\"{ep.instruction}\")")
    fmt = dict(precision=3, suppress_small=True, floatmode="fixed", max_line_width=200)
    print(f"   state  {ep.state.shape}   first row {np.array2string(ep.state[0], **fmt)}")
    print(f"   action {ep.action.shape}   first row {np.array2string(ep.action[0], **fmt)}")
    print(f"   {ep.length} frames = {ep.length / data.fps:.1f} s. Gripper closes at frame "
          f"{int((ep.action[:, 6] > 0).argmax())} (grasp), "
          f"{int((ep.action[:, 6] > 0).sum())} frames closed in total.")

    print("\n4. nested demo subsets (seed 0)")
    splits = {}
    for t in EXPERIMENT_TASKS:
        subsets = {("all" if n is None else str(n)): data.demo_subset(t, n) for n in SUBSET_SIZES}
        assert set(subsets["10"]) <= set(subsets["25"]) <= set(subsets["all"]), "subsets not nested"
        splits[t.key] = dict(suite=t.suite, sim_id=t.sim_id, task_index=t.task_index,
                             instruction=data.instructions[t.task_index], challenge=t.challenge,
                             episodes=subsets)
        print(f"   {t.key:22s} 10: {subsets['10']}")
    print("   ✓ every 10-demo set lies inside its 25-demo set, which lies inside the full set")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(repo_id=data.repo_id, revision=data.revision, seed=0, tasks=splits), indent=2))
    print(f"\n5. wrote {OUT}")


if __name__ == "__main__":
    main()
