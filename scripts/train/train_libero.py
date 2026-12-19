"""Train a policy on LIBERO. All settings live in the JSON config file, including the model type.

The usual entry points are the two bash scripts next to this file, which call it:
    bash scripts/train/train_act_specialists.sh       # ACT: one model per task, all 8 in a row
    bash scripts/train/train_smolvla_generalist.sh    # SmolVLA: one model for all 8 tasks

Called directly:

    # ACT specialist: one task, trained from scratch
    python scripts/train/train_libero.py --config configs/libero/act_specialist.json --tasks object_butter

    # SmolVLA generalist: all 8 tasks in one model, fine-tuned from lerobot/smolvla_base
    python scripts/train/train_libero.py --config configs/libero/smolvla_generalist.json

    # quick smoke test: 300 steps on 10 demos per task
    python scripts/train/train_libero.py --config configs/libero/smolvla_generalist.json \
        --n-demos 10 --steps 300 --out outputs/train_libero/smoke_test

    # list the experiment's tasks
    python scripts/train/train_libero.py --list-tasks

    tensorboard --logdir outputs/train_libero      # watch the loss curves

The command-line flags only override the few values that change between runs of the experiment
(task, number of demos, seed, steps, output folder). Anything else: edit the JSON file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from skill_pipeline.tasks import EXPERIMENT_TASKS
from skill_pipeline.train.loop import train
from skill_pipeline.train.config import load_config


def list_tasks() -> None:
    print(f"{'#':>2s}  {'key (use with --tasks)':22s} {'suite':15s} {'sim id':>6s} {'data idx':>8s}  challenge")
    for i, t in enumerate(EXPERIMENT_TASKS, 1):
        print(f"{i:2d}  {t.key:22s} {t.suite:15s} {t.sim_id:6d} {t.task_index:8d}  {t.challenge}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, help="e.g. configs/libero/act_specialist.json or smolvla_generalist.json")
    p.add_argument("--list-tasks", action="store_true", help="print the experiment's tasks and exit")
    p.add_argument("--tasks", nargs="+", choices=[t.key for t in EXPERIMENT_TASKS],
                   help="override experiment.tasks. One task = specialist (ACT); several = one generalist (SmolVLA needs >= 2)")
    p.add_argument("--n-demos", type=int, help="override experiment.n_demos (demos per task)")
    p.add_argument("--seed", type=int, help="override experiment.seed")
    p.add_argument("--steps", type=int, help="override train.steps")
    p.add_argument("--out", type=str, help="override train.out_dir")
    a = p.parse_args()

    if a.list_tasks:
        list_tasks()
        return

    if a.config is None:
        p.error("--config is required (unless --list-tasks)")
    overrides = {k: v for k, v in {
        "experiment.tasks": a.tasks, "experiment.n_demos": a.n_demos, "experiment.seed": a.seed,
        "train.steps": a.steps, "train.out_dir": a.out}.items() if v is not None}
    cfg = load_config(a.config, overrides)
    print(f"config {a.config}" + (f"  overrides {overrides}" if overrides else ""))
    final = train(cfg)
    print(f"\ndone. final checkpoint: {final}")


if __name__ == "__main__":
    main()
