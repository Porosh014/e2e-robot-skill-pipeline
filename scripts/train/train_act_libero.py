"""Train an ACT specialist on LIBERO. All settings live in the JSON config file.

    # quick smoke test: 300 steps on 10 cream-cheese demos (~1 min)
    python scripts/train/train_act_libero.py --config configs/libero/act_specialist.json \
        --tasks object_cream_cheese --n-demos 10 --steps 300 --out outputs/train_libero/smoke_test

    # a real specialist run: everything as in the file, only the task chosen here
    python scripts/train/train_act_libero.py --config configs/libero/act_specialist.json --tasks object_butter

    # list the experiment's tasks
    python scripts/train/train_act_libero.py --list-tasks

    tensorboard --logdir outputs/train_libero      # watch the loss curves

The command-line flags only override the few values that change between runs of the experiment
(task, number of demos, seed, steps, output folder). Anything else: edit the JSON file.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from skill_pipeline.tasks import EXPERIMENT_TASKS  # noqa: E402
from skill_pipeline.train.act import train  # noqa: E402
from skill_pipeline.train.config import load_config  # noqa: E402


def list_tasks() -> None:
    print(f"{'#':>2s}  {'key (use with --tasks)':22s} {'suite':15s} {'sim id':>6s} {'data idx':>8s}  challenge")
    for i, t in enumerate(EXPERIMENT_TASKS, 1):
        print(f"{i:2d}  {t.key:22s} {t.suite:15s} {t.sim_id:6d} {t.task_index:8d}  {t.challenge}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/libero/act_specialist.json"))
    p.add_argument("--list-tasks", action="store_true", help="print the experiment's tasks and exit")
    p.add_argument("--tasks", nargs="+", choices=[t.key for t in EXPERIMENT_TASKS],
                   help="override experiment.tasks. One task = specialist; several = multi-task ACT, "
                        "which cannot read the instruction")
    p.add_argument("--n-demos", type=int, help="override experiment.n_demos (demos per task)")
    p.add_argument("--seed", type=int, help="override experiment.seed")
    p.add_argument("--steps", type=int, help="override train.steps")
    p.add_argument("--out", type=str, help="override train.out_dir")
    a = p.parse_args()

    if a.list_tasks:
        list_tasks()
        return

    overrides = {k: v for k, v in {
        "experiment.tasks": a.tasks, "experiment.n_demos": a.n_demos, "experiment.seed": a.seed,
        "train.steps": a.steps, "train.out_dir": a.out}.items() if v is not None}
    cfg = load_config(a.config, overrides)
    print(f"config {a.config}" + (f"  overrides {overrides}" if overrides else ""))
    final = train(cfg)
    print(f"\ndone. final checkpoint: {final}")


if __name__ == "__main__":
    main()
