"""Run a trained policy on one LIBERO task in the simulator: videos + per-episode statistics.

    python scripts/eval/evaluate_libero.py --task object_cream_cheese \
        --checkpoint outputs/train_libero/act_object_cream_cheese_alldemos_seed0/checkpoints/last/pretrained_model \
        --m 50 --n 3

    # any policy type works (ACT, SmolVLA): the checkpoint's config says which one it is. The SmolVLA
    # generalist is evaluated per task with the same checkpoint (all 8: scripts/eval/evaluate_smolvla_generalist.sh)
    python scripts/eval/evaluate_libero.py --task object_butter --m 50 --n 3 \
        --checkpoint outputs/train_libero/smolvla_8tasks_alldemos_chunk50_seed0/checkpoints/last/pretrained_model

    # harder: move the cream cheese up to 5 cm from its usual spot, and add action noise
    python scripts/eval/evaluate_libero.py --task object_cream_cheese --checkpoint ... --m 50 --n 3 \
        --object-shift 0.05 --action-noise 0.05

Arguments:
    --task, --checkpoint   which task (key from tasks.py) and which trained model
    --m                    number of simulated episodes
    --n                    save n random successful AND n random failed episodes as videos
    scene / control        --random-layout, --layout-offset, --object-shift, --shift-object,
                           --action-noise, --max-steps, --n-action-steps, --temporal-ensemble-coeff

Writes to --out (default outputs/demo_libero/<task>_<checkpoint run>_<variation>/):
    episodes.csv     one row per episode: outcome, failure stage, scene variation, object/hand stats
    summary.json     success rate with 95% CI, failure stages, all settings
    videos/          success_ep<i>.mp4 / failure_ep<i>.mp4: scene camera | wrist camera
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import imageio
import numpy as np
import torch

from skill_pipeline.checkpoints import load_policy
from skill_pipeline.evaluation import sim
from skill_pipeline.evaluation.metrics import wilson_interval
from skill_pipeline.evaluation.rollout import run_episode
from skill_pipeline.tasks import EXPERIMENT_TASKS, get_task
from skill_pipeline.utils import unique_dir

VIDEO_FPS = 20  # LIBERO's controller runs at 20 steps per second, so videos play in real time


def _te_arg(s: str):
    return s.lower() if s.lower() in ("auto", "none") else float(s)


def resolve_execution(a) -> str:
    """Turn --temporal-ensemble-coeff 'auto'/'none' into a number or None, from the checkpoint's policy type.
    'auto' keeps ACT's old default (0.01, which overrides --n-action-steps: pass 'none' for chunked
    execution); SmolVLA has no temporal ensembling, so it uses --n-action-steps or its config's value."""
    from lerobot.configs.policies import PreTrainedConfig

    policy_type = PreTrainedConfig.from_pretrained(a.checkpoint).type
    if a.temporal_ensemble_coeff == "auto":
        a.temporal_ensemble_coeff = 0.01 if policy_type == "act" else None
    elif a.temporal_ensemble_coeff == "none":
        a.temporal_ensemble_coeff = None
    # ACT runs as one .engine file; SmolVLA as a folder holding prefix.engine + expert.engine
    if a.engine and policy_type == "act" and not a.engine.is_file():
        raise SystemExit(f"--engine for ACT is a .engine file (from quantise_act.py), got {a.engine}")
    if a.engine and policy_type == "smolvla" and not (a.engine / "prefix.engine").is_file():
        raise SystemExit(f"--engine for SmolVLA is a plan folder with prefix.engine + expert.engine "
                         f"(from quantise_smolvla.py), got {a.engine}")
    return policy_type


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=[t.key for t in EXPERIMENT_TASKS])
    p.add_argument("--checkpoint", required=True, type=Path, help="a .../pretrained_model folder")
    p.add_argument("--m", type=int, default=50, help="number of episodes to simulate")
    p.add_argument("--n", type=int, default=3, help="videos to save per outcome (successes and failures)")
    p.add_argument("--seed", type=int, default=0, help="controls object shifts, noise and video choice")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g = p.add_argument_group("scene variation (defaults = the standard LIBERO benchmark protocol)")
    g.add_argument("--random-layout", action="store_true",
                   help="sample object positions freshly instead of LIBERO's 50 fixed starting layouts")
    g.add_argument("--layout-offset", type=int, default=0, help="episode i uses fixed layout (offset + i) %% 50")
    g.add_argument("--object-shift", type=float, default=0.0,
                   help="move an object by a random amount up to this many metres in x and y")
    g.add_argument("--shift-object", default=None, help="which object to move (default: the task's main object)")
    g.add_argument("--action-noise", type=float, default=0.0, help="std of noise added to motion actions")
    g.add_argument("--max-steps", type=int, default=None, help="episode time limit (default: LIBERO's per suite)")
    c = p.add_argument_group("how the policy is executed (no retraining needed)")
    c.add_argument("--n-action-steps", type=int, default=None, help="execute this many actions per prediction")
    c.add_argument("--temporal-ensemble-coeff", type=_te_arg, default="auto",
                   help="e.g. 0.01 = temporal ensembling; 'none' switches it off; "
                        "'auto' (default) = 0.01 for ACT, none for policies without ensembling (SmolVLA)")
    c.add_argument("--engine", type=Path, default=None,
                   help="run the network as TensorRT instead of PyTorch. ACT: an .engine file (quantise_act.py); "
                        "SmolVLA: a plan folder with prefix.engine + expert.engine (quantise_smolvla.py). "
                        "The action queue / ensembling and pre/post-processing stay identical")
    return p.parse_args()


def engine_plan(engine: Path) -> str:
    """The precision plan an engine belongs to: its folder (<export>/<plan>/act_<plan>.engine for ACT,
    <export>/<plan>/ itself for SmolVLA)."""
    return engine.name if engine.is_dir() else engine.parent.name


def default_out(a) -> Path:
    run = a.checkpoint.resolve().parents[2].name  # .../<run>/checkpoints/<step>/pretrained_model
    step = a.checkpoint.resolve().parent.name
    tags = [f"shift{a.object_shift}" if a.object_shift else "", f"noise{a.action_noise}" if a.action_noise else "",
            "randlayout" if a.random_layout else "", f"nas{a.n_action_steps}" if a.n_action_steps else "",
            f"te{a.temporal_ensemble_coeff}" if a.temporal_ensemble_coeff is not None else "",
            f"trt-{engine_plan(a.engine)}" if a.engine else ""]
    return Path("outputs/demo_libero") / "_".join([a.task, run, step] + [t for t in tags if t] or ["standard"])


def main():
    a = parse_args()
    resolve_execution(a)  # before default_out(): the folder name records the real setting
    task = get_task(a.task)
    out = a.out or default_out(a)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    print(f"task {task.key}: \"{task.challenge}\"  ->  simulator {task.suite} / task {task.sim_id}")
    policy, pre, post = load_policy(a.checkpoint, a.device, a.n_action_steps, a.temporal_ensemble_coeff)
    if a.engine:
        from skill_pipeline.deploy.trt_engine import use_engine

        use_engine(policy, a.engine, a.device)
        print(f"network: TensorRT engine {a.engine}")
    print(f"policy {policy.config.type} from {a.checkpoint}  (chunk {policy.config.chunk_size}, "
          f"executes {policy.config.n_action_steps}, ensembling {getattr(policy.config, 'temporal_ensemble_coeff', None)})")

    variation = sim.Variation(random_layout=a.random_layout, layout_offset=a.layout_offset,
                              object_shift=a.object_shift, shift_object=a.shift_object, action_noise=a.action_noise)
    env = sim.make_env(task, random_layout=a.random_layout, episode_length=a.max_steps)
    print(f"instruction \"{env.task_description}\", main object {sim.main_object(env)}, "
          f"max {env._max_episode_steps} steps, variation {variation}\n")

    # Every episode is recorded to a temporary video; after all m episodes we know the outcomes and
    # keep n random successes and n random failures. (Keeping all frames in memory would need GBs.)
    tmp = Path(tempfile.mkdtemp(prefix="evaluate_libero_"))
    results = []
    for i in range(a.m):
        res = run_episode(env, policy, pre, post, variation, episode=i, seed=a.seed * 10_000 + i,
                          instruction=env.task_description, record=True, rng=rng)
        imageio.mimsave(tmp / f"{i}.mp4", res.frames, fps=VIDEO_FPS)
        res.frames = []
        results.append(res)
        print(f"episode {i:3d}  layout {str(res.scene['layout']):>6s}  {'SUCCESS' if res.success else 'fail   '}  "
              f"{res.steps:3d} steps  stage {res.failure_stage:13s} lift {res.stats['obj_max_lift_m']:.3f} m  "
              f"[{res.steps / res.wall_s:.0f} steps/s]")
    env.close()

    # videos: n random of each outcome
    saved = {}
    for outcome, label in [(True, "success"), (False, "failure")]:
        eps = [r.episode for r in results if r.success == outcome]
        chosen = sorted(rng.choice(eps, size=min(a.n, len(eps)), replace=False).tolist()) if eps else []
        for e in chosen:
            shutil.copy(tmp / f"{e}.mp4", out / "videos" / f"{label}_ep{e}.mp4")
        saved[label] = chosen
    shutil.rmtree(tmp)

    # per-episode CSV
    rows = [r.row() for r in results]
    for row in rows:
        row["video"] = (f"videos/{'success' if row['success'] else 'failure'}_ep{row['episode']}.mp4"
                        if row["episode"] in saved["success"] + saved["failure"] else "")
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # summary
    k, m = sum(r.success for r in results), len(results)
    lo, hi = wilson_interval(k, m)
    stages = {s: sum(r.failure_stage == s for r in results) for s in ["success", "never_reached", "not_lifted", "not_placed"]}
    succ_steps = [r.steps for r in results if r.success]
    summary = dict(task=task.key, suite=task.suite, sim_id=task.sim_id, instruction=env.task_description,
                   checkpoint=str(a.checkpoint), episodes=m, successes=k, success_rate=k / m,
                   ci95=[round(lo, 4), round(hi, 4)], failure_stages=stages,
                   mean_steps_success=float(np.mean(succ_steps)) if succ_steps else None,
                   videos=saved, args={kk: str(v) if isinstance(v, Path) else v for kk, v in vars(a).items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nsuccess rate {k}/{m} = {k / m:.0%}   (95% CI {lo:.0%} – {hi:.0%})")
    print("stages: " + "  ".join(f"{s} {c}" for s, c in stages.items()))
    if succ_steps:
        print(f"successful episodes took {np.mean(succ_steps):.0f} ± {np.std(succ_steps):.0f} steps")
    print(f"videos: {saved}\nwrote {out / 'episodes.csv'}, {out / 'summary.json'}")


if __name__ == "__main__":
    main()
