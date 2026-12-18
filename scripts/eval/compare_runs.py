"""Compare two closed-loop evaluations of the same tasks, layout by layout (e.g. PyTorch vs TensorRT).

    python scripts/eval/compare_runs.py                        # SmolVLA PyTorch vs TensorRT FP16 (defaults)
    python scripts/eval/compare_runs.py \
        --a "outputs/demo_libero/{task}_act_{task}_alldemos_chunk20_seed0_030000_nas10_te0.01" \
        --b "outputs/demo_libero/{task}_act_{task}_alldemos_chunk20_seed0_030000_nas10_te0.01_trt-int8_planned" \
        --tasks goal_bowl_plate goal_bowl_stove

--a / --b are evaluation folders (from evaluate_libero.py) with {task} where the task key goes. Both runs
must use the same layouts and seeds (episode i = layout i, seed i), which evaluate_libero.py does by default,
so episode i of A and episode i of B faced the same scene. Per task and in total it reports:
    success      successes of A and B
    only A/B     layouts only one of them solved: the disagreements, the only evidence of a difference
    p            exact McNemar test on those disagreements (see metrics.mcnemar_exact_p)
    steps        mean episode length of the layouts BOTH solved (same scenes, so directly comparable)
    steps/s      simulation speed, the whole loop (network + simulator)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from skill_pipeline.evaluation.metrics import mcnemar_exact_p

RUN = "smolvla_8tasks_alldemos_chunk50_seed0_run5_060000"
TASKS = ["goal_bowl_stove", "goal_bowl_plate", "spatial_between", "spatial_next_ramekin",
         "object_cream_cheese", "object_butter", "long_stove_moka", "long_soup_cheese"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", default=f"outputs/demo_libero/{{task}}_{RUN}", help="folder template of run A")
    p.add_argument("--b", default=f"outputs/demo_libero/{{task}}_{RUN}_trt-fp16", help="folder template of run B")
    p.add_argument("--names", nargs=2, default=["PyTorch", "TensorRT"], help="labels of A and B")
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--out", type=Path, default=None, help="also write the numbers to this .json file")
    return p.parse_args()


def load_episodes(folder: Path) -> dict[int, dict]:
    """episodes.csv of one evaluation, keyed by episode number."""
    with open(folder / "episodes.csv") as f:
        return {int(row["episode"]): row for row in csv.DictReader(f)}


def compare_task(a: dict[int, dict], b: dict[int, dict]) -> dict:
    """Pair the episodes of one task by number and count agreements and disagreements."""
    shared = sorted(set(a) & set(b))
    for i in shared:   # same episode number must mean the same scene
        if (a[i]["layout"], a[i]["seed"]) != (b[i]["layout"], b[i]["seed"]):
            raise ValueError(f"episode {i}: layout/seed differ ({a[i]['layout']}/{a[i]['seed']} vs "
                             f"{b[i]['layout']}/{b[i]['seed']}); the runs are not paired")
    won_a = [i for i in shared if a[i]["success"] == "1"]
    won_b = [i for i in shared if b[i]["success"] == "1"]
    both = sorted(set(won_a) & set(won_b))
    only_a, only_b = sorted(set(won_a) - set(won_b)), sorted(set(won_b) - set(won_a))

    def mean(rows, key):
        return round(sum(float(r[key]) for r in rows) / len(rows), 1) if rows else None

    return dict(
        episodes=len(shared), success_a=len(won_a), success_b=len(won_b), both=len(both),
        only_a=only_a, only_b=only_b, p=mcnemar_exact_p(len(only_a), len(only_b)),
        steps_both_a=mean([a[i] for i in both], "steps"), steps_both_b=mean([b[i] for i in both], "steps"),
        steps_per_s_a=mean([a[i] for i in shared], "steps_per_s"), steps_per_s_b=mean([b[i] for i in shared], "steps_per_s"),
    )


def main():
    args = parse_args()
    name_a, name_b = args.names
    results = {}
    for task in args.tasks:
        folder_a, folder_b = Path(args.a.format(task=task)), Path(args.b.format(task=task))
        missing = [str(f) for f in (folder_a, folder_b) if not (f / "episodes.csv").exists()]
        if missing:
            print(f"{task}: skipped, no episodes.csv in {missing}")
            continue
        results[task] = compare_task(load_episodes(folder_a), load_episodes(folder_b))

    # totals: every task's layouts pooled
    total = dict(episodes=sum(r["episodes"] for r in results.values()),
                 success_a=sum(r["success_a"] for r in results.values()),
                 success_b=sum(r["success_b"] for r in results.values()),
                 only_a=sum(len(r["only_a"]) for r in results.values()),
                 only_b=sum(len(r["only_b"]) for r in results.values()))
    total["p"] = mcnemar_exact_p(total["only_a"], total["only_b"])

    print(f"\n{'task':22s} {name_a:>9s} {name_b:>9s} {'only A':>7s} {'only B':>7s} {'p':>6s} "
          f"{'steps A/B (both solved)':>24s} {'steps/s A/B':>12s}")
    for task, r in results.items():
        n = r["episodes"]
        steps = f"{r['steps_both_a']} / {r['steps_both_b']}" if r["both"] else "-"
        print(f"{task:22s} {r['success_a']:4d}/{n:<4d} {r['success_b']:4d}/{n:<4d} {len(r['only_a']):7d} "
              f"{len(r['only_b']):7d} {r['p']:6.2f} {steps:>24s} {r['steps_per_s_a']:>5} / {r['steps_per_s_b']:<5}")
    n = total["episodes"]
    if n:
        print(f"{'TOTAL':22s} {total['success_a']:4d}/{n:<4d} {total['success_b']:4d}/{n:<4d} {total['only_a']:7d} "
              f"{total['only_b']:7d} {total['p']:6.2f}")
        print(f"\n{name_a} {total['success_a'] / n:.1%}, {name_b} {total['success_b'] / n:.1%}. "
              f"Only A / only B = layouts solved by one run alone; p = exact McNemar test on those.")
    if args.out:
        args.out.write_text(json.dumps(dict(a=args.a, b=args.b, names=args.names, tasks=results, total=total), indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
