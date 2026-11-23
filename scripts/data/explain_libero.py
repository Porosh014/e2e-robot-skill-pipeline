"""Explain the LIBERO dataset (lerobot/libero) before training on it.

    python scripts/data/explain_libero.py                 # overview + details for the LIBERO-Goal suite
    python scripts/data/explain_libero.py --suite spatial # or: object, goal, 10

Prints a guided tour in the terminal and writes to outputs/data_inspection/libero/<suite>/:
    summary.json   every number printed
    frames.png     both cameras at start / middle / end of one demo per task
    actions.png    every demo's 7 action values over time, for one task
    lengths.png    how long the demos of each task are

How LIBERO differs from the ALOHA cube data you know:
                    ALOHA transfer-cube            LIBERO
    robot           2 arms, 14 joints              1 Franka Panda arm + gripper
    tasks           1                              40, each named by a text instruction
    demos           50                             1693 (about 40-50 per task)
    camera(s)       1 top camera, 480x640          2 cameras, 256x256: scene camera + wrist camera
    rate            50 fps                         10 fps
    action          14 absolute joint targets      7 values: how far to MOVE the hand (delta), + gripper
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
import torch  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata  # noqa: E402
from lerobot.datasets.video_utils import decode_video_frames  # noqa: E402

# Plot colours and style.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e4e3de", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 9, "lines.linewidth": 0.8,
})

# What each number in a frame means (LIBERO with the OSC_POSE controller, OpenVLA-style conversion).
STATE_NAMES = ["hand x", "hand y", "hand z",                       # gripper position in metres
               "hand rot ax", "hand rot ay", "hand rot az",        # gripper orientation (axis-angle)
               "finger 1", "finger 2"]                             # finger positions (open ≈ ±0.04 m)
ACTION_NAMES = ["move x", "move y", "move z",                      # how far to move the hand this step
                "rotate x", "rotate y", "rotate z",                # how far to rotate the hand this step
                "gripper"]                                         # -1 = open, +1 = close

# The four suites of LIBERO. Each suite tests a different kind of generalisation. The numbers are the
# dataset's task_index values, listed in LIBERO's own task-id order (so position i = LIBERO task id i,
# which is what the simulator uses when you evaluate). Mapping checked against libero.libero.benchmark.
SUITES = {
    "spatial": dict(name="LIBERO-Spatial", task_index=[34, 37, 38, 35, 31, 32, 30, 33, 36, 39],
                    idea="same objects, different LAYOUTS: which black bowl to pick depends on where it is"),
    "object": dict(name="LIBERO-Object", task_index=[24, 22, 26, 23, 21, 28, 27, 25, 29, 20],
                   idea="same layout, different OBJECTS: pick up item X and put it in the basket"),
    "goal": dict(name="LIBERO-Goal", task_index=[19, 17, 14, 12, 18, 15, 13, 16, 10, 11],
                 idea="same scene and objects, different GOALS: only the instruction says what to do"),
    "10": dict(name="LIBERO-10 (Long)", task_index=[5, 7, 3, 8, 0, 9, 1, 4, 6, 2],
               idea="LONG tasks made of two sub-tasks, e.g. 'turn on the stove and put the moka pot on it'"),
}


def header(title: str) -> None:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


# ----------------------------------------------------------------------------- loading
def load_low_dim(repo_id: str) -> pd.DataFrame:
    """All frames' numbers (state, action, indices) without the videos.

    The full dataset is ~2 GB, almost all of it video. The numbers alone are ~20 MB of parquet, so we
    download only those for the statistics and fetch video just for the few demos we look at.
    """
    root = snapshot_download(repo_id, repo_type="dataset", allow_patterns=["data/*", "meta/*"])
    files = sorted(Path(root, "data").rglob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def per_episode(frames: pd.DataFrame, fps: float) -> pd.DataFrame:
    g = frames.groupby("episode_index")
    eps = pd.DataFrame({"task_index": g["task_index"].first(), "length": g.size()})
    eps["seconds"] = eps["length"] / fps
    return eps


# ----------------------------------------------------------------------------- printed tour
def explain_frame(meta: LeRobotDatasetMetadata) -> None:
    header("1. WHAT ONE FRAME CONTAINS  (one row of the dataset = one moment, 0.1 s apart)")
    f = meta.features
    for cam, role in [("observation.images.image", "scene camera, looks at the table from the front"),
                      ("observation.images.image2", "wrist camera, mounted on the gripper")]:
        print(f"  {cam:28s} {f[cam]['shape']}  {role}")
    print(f"  {'observation.state':28s} {f['observation.state']['shape']}  where the hand is now:")
    s_min, s_max = meta.stats["observation.state"]["min"], meta.stats["observation.state"]["max"]
    for i, n in enumerate(STATE_NAMES):
        print(f"      [{i}] {n:12s} range {s_min[i]:+.3f} .. {s_max[i]:+.3f}")
    print(f"  {'action':28s} {f['action']['shape']}  what to do next:")
    a_min, a_max = meta.stats["action"]["min"], meta.stats["action"]["max"]
    for i, n in enumerate(ACTION_NAMES):
        print(f"      [{i}] {n:12s} range {a_min[i]:+.3f} .. {a_max[i]:+.3f}")
    print("""
  Key difference to ALOHA: the action is a small MOVE of the hand ("go 1 cm left"), not a joint angle.
  The robot's controller works out the joint motions itself. Values are scaled to [-1, 1]; at 10 fps
  each step is a small nudge. The gripper value is only ever -1 (open) or +1 (close).
  Plus a text instruction per demo (the 'task'), which ACT ignores and SmolVLA reads.""")


def explain_suites(eps: pd.DataFrame, tasks: dict[int, str]) -> dict:
    header("2. THE 40 TASKS ARE GROUPED INTO 4 SUITES OF 10")
    out = {}
    print(f"  {'suite':18s} {'tasks':>5s} {'demos':>6s} {'avg demo length':>16s}   what changes between its tasks")
    for key, s in SUITES.items():
        e = eps[eps.task_index.isin(s["task_index"])]
        print(f"  {s['name']:18s} {len(s['task_index']):5d} {len(e):6d} {e.seconds.mean():12.1f} s     {s['idea']}")
        out[key] = dict(n_demos=int(len(e)), mean_seconds=float(e.seconds.mean()))
    print(f"  {'total':18s} {len(tasks):5d} {len(eps):6d}")

    # The instructions of every suite, so you can see what "changes between its tasks" looks like.
    for key, s in SUITES.items():
        print(f"\n  {s['name']}  ({s['idea']})")
        print(f"    {'sim id':>6s} {'data idx':>8s} {'demos':>5s}   instruction")
        for sim_id, ti in enumerate(s["task_index"]):
            n = int((eps.task_index == ti).sum())
            print(f"    {sim_id:6d} {ti:8d} {n:5d}   {tasks[ti]}")
        out[key]["tasks"] = [dict(sim_id=i, task_index=ti, instruction=tasks[ti])
                             for i, ti in enumerate(s["task_index"])]
    return out


def explain_suite(eps: pd.DataFrame, tasks: dict[int, str], suite: str) -> list[dict]:
    s = SUITES[suite]
    header(f"3. {s['name'].upper()} IN DETAIL")
    print("  'sim id' is the task number the LIBERO simulator uses; 'data idx' is task_index in the dataset.")
    print("  They differ, so always convert between them when you evaluate.\n")
    print(f"  {'sim id':>6s} {'data idx':>8s} {'demos':>5s} {'length (s) mean±std  [min–max]':>32s}   instruction")
    rows = []
    for sim_id, ti in enumerate(s["task_index"]):
        e = eps[eps.task_index == ti].seconds
        print(f"  {sim_id:6d} {ti:8d} {len(e):5d}   {e.mean():5.1f} ± {e.std():4.1f}  [{e.min():4.1f}–{e.max():4.1f}]"
              f"      {tasks[ti]}")
        rows.append(dict(sim_id=sim_id, task_index=ti, instruction=tasks[ti], n_demos=int(len(e)),
                         mean_s=float(e.mean()), std_s=float(e.std()), min_s=float(e.min()), max_s=float(e.max())))
    return rows


def explain_one_demo(frames: pd.DataFrame, ep: int, instruction: str, fps: float) -> None:
    header(f"4. ONE DEMO, STEP BY STEP  (episode {ep}: \"{instruction}\")")
    d = frames[frames.episode_index == ep]
    act, state = np.stack(d["action"].to_numpy()), np.stack(d["observation.state"].to_numpy())
    grip = act[:, 6]
    changes = np.where(np.diff(np.sign(grip)) != 0)[0] + 1
    events = [f"{c} ({c / fps:.1f} s, -> {'close' if grip[c] > 0 else 'open'})" for c in changes]
    print(f"  {len(d)} steps = {len(d) / fps:.1f} s.  Gripper commands change at step(s) "
          f"{', '.join(events) or 'never'}")
    print(f"\n  {'step':>4s}  {'hand position (m)':>24s}   {'action: move xyz':>24s}  {'gripper':>7s}")
    for t in sorted(set(np.linspace(0, len(d) - 1, 8).astype(int)) | set(changes)):
        print(f"  {t:4d}  {np.array2string(state[t, :3], precision=3, sign='+'):>24s}   "
              f"{np.array2string(act[t, :3], precision=2, sign='+'):>24s}  {'close' if grip[t] > 0 else 'open':>7s}")
    print("\n  Read it like this: each row says 'the hand is HERE, now move it by THIS much'.")


# ----------------------------------------------------------------------------- figures
def episode_frames(repo_id: str, meta: LeRobotDatasetMetadata, ep: int, cam: str, steps: list[int]) -> torch.Tensor:
    """Decode a few frames of one demo straight from its video file.

    LeRobot stores many demos back to back in one mp4 per camera; the episode metadata says which file
    a demo is in and at what time it starts. We download just that file and seek to the frames we want.
    """
    key = f"observation.images.{cam}"
    rel = str(meta.get_video_file_path(ep, key))
    root = snapshot_download(repo_id, repo_type="dataset", allow_patterns=[rel])
    start = meta.episodes[ep][f"videos/{key}/from_timestamp"]
    return decode_video_frames(Path(root, rel), [start + s / meta.fps for s in steps], tolerance_s=0.5 / meta.fps)


def plot_frames(repo_id: str, meta: LeRobotDatasetMetadata, eps: pd.DataFrame, suite: str,
                tasks: dict[int, str], path: Path) -> None:
    """One demo per task: scene and wrist camera at the start, middle and end."""
    ti_list = SUITES[suite]["task_index"]
    chosen = [int(eps[eps.task_index == ti].index[0]) for ti in ti_list]

    fig, axes = plt.subplots(len(chosen), 6, figsize=(10, 1.9 * len(chosen)))
    for r, (ep, ti) in enumerate(zip(chosen, ti_list)):
        n = int(eps.loc[ep, "length"])
        steps = [0, n // 2, n - 1]
        imgs = {cam: episode_frames(repo_id, meta, ep, cam, steps) for cam in ("image", "image2")}
        for c, (k, cam) in enumerate([(k, cam) for k in range(3) for cam in ("image", "image2")]):
            axes[r, c].imshow(imgs[cam][k].permute(1, 2, 0).numpy())
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([]), axes[r, c].grid(False)
            if r == len(chosen) - 1:
                axes[r, c].set_xlabel(f"{['start', 'middle', 'end'][c // 2]} · {['scene', 'wrist'][c % 2]}")
        # Row label above the row; kept out of the layout so it doesn't shrink the images.
        label = axes[r, 0].text(0, 1.03, f"sim id {r}:  {tasks[ti]}", transform=axes[r, 0].transAxes,
                                fontsize=8, ha="left", va="bottom")
        label.set_in_layout(False)
    fig.suptitle(f"{SUITES[suite]['name']}: one demo per task", fontsize=11)
    fig.tight_layout(h_pad=1.6)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_actions(frames: pd.DataFrame, eps: pd.DataFrame, ti: int, instruction: str, path: Path) -> None:
    """All demos of one task overlaid: how consistent are the humans?"""
    fig, axes = plt.subplots(7, 1, figsize=(9, 10), sharex=True)
    for ep in eps[eps.task_index == ti].index:
        a = np.stack(frames[frames.episode_index == ep]["action"].to_numpy())
        for j in range(7):
            axes[j].plot(np.arange(len(a)) / 10, a[:, j], color=C1, alpha=0.25)
    for j, n in enumerate(ACTION_NAMES):
        axes[j].set_ylabel(n, rotation=0, ha="right", va="center")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"every demo of: \"{instruction}\"", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_lengths(eps: pd.DataFrame, suite: str, path: Path) -> None:
    ti_list = SUITES[suite]["task_index"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    rng = np.random.default_rng(0)
    for sim_id, ti in enumerate(ti_list):
        s = eps[eps.task_index == ti].seconds.to_numpy()
        ax.scatter(sim_id + rng.uniform(-0.15, 0.15, len(s)), s, s=10, color=C1, alpha=0.6, linewidths=0)
        ax.plot([sim_id - 0.3, sim_id + 0.3], [np.median(s)] * 2, color=INK, lw=1.5)
    ax.set_xticks(range(len(ti_list)), [f"sim id {i}" for i in range(len(ti_list))])
    ax.set_ylabel("demo length (s)")
    ax.set_title(f"{SUITES[suite]['name']}: each dot is one demo, line = median. Far-off dots are worth watching.")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", default="lerobot/libero")
    p.add_argument("--suite", choices=list(SUITES), default="goal")
    p.add_argument("--out", type=Path, default=Path("outputs/data_inspection/libero"))
    p.add_argument("--no-frames", action="store_true", help="skip frames.png (avoids downloading video)")
    args = p.parse_args()
    out = args.out / args.suite
    out.mkdir(parents=True, exist_ok=True)

    meta = LeRobotDatasetMetadata(args.repo_id)
    tasks = {int(i): t for t, i in zip(meta.tasks.index, meta.tasks["task_index"])}
    frames = load_low_dim(args.repo_id)
    eps = per_episode(frames, meta.fps)

    header("LIBERO: a benchmark of 40 kitchen/table tasks for ONE robot arm, each told by a sentence")
    print(f"  {meta.total_episodes} demos, {meta.total_frames} frames, {meta.fps:.0f} fps, robot: {meta.robot_type} "
          f"(Franka Panda, 7 joints + 2-finger gripper)")
    print(f"  {len(tasks)} tasks.  Demos were recorded by humans with a teleoperation device in the MuJoCo simulator.")

    explain_frame(meta)
    suites = explain_suites(eps, tasks)
    rows = explain_suite(eps, tasks, args.suite)
    first_ti = SUITES[args.suite]["task_index"][0]
    explain_one_demo(frames, int(eps[eps.task_index == first_ti].index[0]), tasks[first_ti], meta.fps)

    header("5. FIGURES")
    plot_lengths(eps, args.suite, out / "lengths.png")
    plot_actions(frames, eps, first_ti, tasks[first_ti], out / "actions.png")
    print(f"  {out / 'lengths.png'}\n  {out / 'actions.png'}")
    if not args.no_frames:
        plot_frames(args.repo_id, meta, eps, args.suite, tasks, out / "frames.png")
        print(f"  {out / 'frames.png'}")

    (out / "summary.json").write_text(json.dumps(dict(
        repo_id=args.repo_id, total_demos=meta.total_episodes, total_frames=meta.total_frames, fps=meta.fps,
        suites=suites, suite=args.suite, tasks=rows), indent=2))
    print(f"  {out / 'summary.json'}")


if __name__ == "__main__":
    main()
