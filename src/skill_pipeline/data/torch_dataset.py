"""The torch Dataset a training run reads from.

We do not write our own Dataset class: LeRobot's LeRobotDataset already is a torch.utils.data.Dataset
that decodes the camera videos, and it is what lerobot-train uses. Our job is to configure it with
the experiment's two decisions:

    1. WHICH demos   episode ids from data.demo_subset(), so a run sees exactly its 10 / 25 / all demos
                     of one task (specialist) or of all 8 tasks together (generalist).
    2. WHAT a sample contains
                     the observation at time t, plus the NEXT chunk_size actions t, t+1, ..., t+chunk-1.
                     Both ACT and SmolVLA predict a whole chunk of future actions, so that chunk is the
                     training target. LeRobot builds it from `delta_timestamps`.

One sample (= one moment t of one demo), as the model receives it:

    observation.images.image    (3, 256, 256) float in [0, 1]   scene camera at t
    observation.images.image2   (3, 256, 256) float in [0, 1]   wrist camera at t
    observation.state           (8,)                            hand pose at t
    action                      (chunk_size, 7)                 actions t ... t+chunk_size-1
    action_is_pad               (chunk_size,) bool              True where t+i is past the demo's end
    task                        str                             the instruction (SmolVLA reads it)

action_is_pad: near the end of a demo there are fewer than chunk_size future actions left. LeRobot
fills the missing ones by repeating the last action and marks them True here, so the loss ignores them
(you saw the same mask in ACT's L1 loss on the cube task).

    training_data(task_keys, n_demos, seed, chunk_size)   a run's demos and dataset
    make_loader(dataset, batch_size, num_workers, device)  the training DataLoader
    sample_frames(episodes, chunk_size, n, seed)          a few raw frames, to test exported networks
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from skill_pipeline.data.libero import REPO_ID, REVISION, LiberoData
from skill_pipeline.tasks import Task, get_task

# 50 actions at 10 fps = 5 s of future. Both models use the same chunk so the comparison is fair.
# (ACT on the cube used 100 at 50 fps = 2 s; LIBERO demos are 9-27 s long, so 100 here would be 10 s,
# most of a demo.) SmolVLA's default is 50.
DEFAULT_CHUNK_SIZE = 50


def local_copy(repo_id: str = REPO_ID, revision: str = REVISION) -> Path:
    """Path to a complete local copy of the dataset at the pinned revision (downloads ~2 GB once).

    Passing this folder to LeRobotDataset as `root` means it reads only these files and never mixes in
    files from another version, which is what caused the "corresponds to no data" error earlier: the
    default cache held only part of the dataset.
    """
    return Path(snapshot_download(repo_id, repo_type="dataset", revision=revision))


def episodes_for(data: LiberoData, tasks: list[Task], n_demos: int | None, seed: int = 0) -> list[int]:
    """The demo ids for a run: n_demos of EACH task (None = all), using the nested subsets."""
    return sorted(e for t in tasks for e in data.demo_subset(t, n_demos, seed))


def make_dataset(episodes: list[int], chunk_size: int = DEFAULT_CHUNK_SIZE, fps: float = 10.0) -> LeRobotDataset:
    """A LeRobotDataset over only these demos, where each sample carries a chunk of future actions.

    delta_timestamps says "for this key, also load the frames at these time offsets from t":
        action: [0.0, 0.1, ..., 4.9]  -> actions t ... t+49
    Keys not listed (cameras, state) are loaded at t only.
    """
    return LeRobotDataset(
        REPO_ID,
        root=local_copy(),
        revision=REVISION,
        episodes=episodes,
        delta_timestamps={"action": [i / fps for i in range(chunk_size)]},
    )


def training_data(task_keys: list[str], n_demos: int | None, seed: int, chunk_size: int):
    """The demos and dataset of a training run: n_demos of each task (None = all), chunks of chunk_size.

    Returns (data, episodes, dataset): the LiberoData tables, the chosen demo ids (saved in run.json),
    and the LeRobotDataset over them.
    """
    data = LiberoData()
    tasks = [get_task(k) for k in task_keys]
    episodes = episodes_for(data, tasks, n_demos, seed)
    # The dataset's action chunk must match the model's chunk_size: one setting, read from the config.
    dataset = make_dataset(episodes, chunk_size=chunk_size, fps=data.fps)
    return data, episodes, dataset


def make_loader(dataset: LeRobotDataset, batch_size: int, num_workers: int, device: str) -> torch.utils.data.DataLoader:
    """The training DataLoader: shuffled, full batches only, workers kept alive between epochs."""
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=device == "cuda", drop_last=True, persistent_workers=num_workers > 0)


def spread_evenly(items: list, k: int) -> list:
    """k items picked at even spacing from first to last (all of them if k >= len), in order.
    Used to take a few demos that cover every task of a run, whose demo list is sorted by task."""
    positions = np.linspace(0, len(items) - 1, min(k, len(items))).astype(int)
    return sorted({items[i] for i in positions})


def sample_frames(episodes: list[int], chunk_size: int, n: int, seed: int) -> list[dict]:
    """n random frames from these demos, as the simulator would give them (not yet pre-processed).

    Each frame: both camera images, the state and the instruction ("task"), with a batch dimension
    of 1. The same seed gives the same frames. Used to test exported networks on real inputs.
    """
    dataset = make_dataset(episodes, chunk_size, fps=10)
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)
    frames = []
    for i in sorted(picked.tolist()):
        sample = dataset[i]
        frame = {k: v.unsqueeze(0) for k, v in sample.items() if k.startswith("observation.")}
        frame["task"] = [sample["task"]]                     # the instruction (ACT ignores it)
        frames.append(frame)
    return frames
