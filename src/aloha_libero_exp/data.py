"""Read the lerobot/libero dataset into simple tables and arrays.

How the dataset is laid out (LeRobot format v3), and what this module turns it into:

    meta/info.json        shapes, fps, feature names                 -> LiberoData.meta
    meta/tasks.parquet    instruction text  <->  task_index (40 rows) -> LiberoData.instructions
    data/*.parquet        ONE ROW PER FRAME, all 1693 demos back to back:
                            index, episode_index, frame_index, timestamp, task_index,
                            observation.state (8,), action (7,)       -> LiberoData.frames
    videos/<camera>/*.mp4 the camera images, many demos per file    (not loaded here)

From the frame table we build an EPISODE table (one row per demo) because almost every question in
the experiment is about demos, not frames: "which demos belong to task 22?", "how long are they?",
"train on 10 of them".

Only the ~20 MB of numbers are downloaded here. Video (~2 GB) is fetched by LeRobot when training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

from aloha_libero_exp.tasks import Task

REPO_ID = "lerobot/libero"
# The dataset version this experiment was built on (Hub commit of 2026-06-08). Pinning it means a
# later upload to the Hub cannot silently change your training data or your results.
REVISION = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"


@dataclass
class EpisodeData:
    """The numbers of one demo, as arrays with one row per frame (10 frames per second)."""

    episode_index: int
    task_index: int
    instruction: str
    state: np.ndarray    # (T, 8)  hand position xyz, hand rotation (axis-angle), 2 finger positions
    action: np.ndarray   # (T, 7)  move xyz, rotate xyz, gripper (-1 open / +1 close)

    @property
    def length(self) -> int:
        return len(self.action)


class LiberoData:
    """The whole dataset's low-dimensional data, loaded once and queried many times."""

    def __init__(self, repo_id: str = REPO_ID, revision: str = REVISION):
        self.repo_id, self.revision = repo_id, revision
        self.meta = LeRobotDatasetMetadata(repo_id, revision=revision)
        self.fps = self.meta.fps

        # tasks.parquet stores the instruction TEXT as the row index and task_index as the column.
        self.instructions: dict[int, str] = {
            int(i): text for text, i in zip(self.meta.tasks.index, self.meta.tasks["task_index"])}

        self.frames = self._load_frames()
        self.episodes = self._build_episode_table()

    # ------------------------------------------------------------------ loading
    def _load_frames(self) -> pd.DataFrame:
        """All frames of all demos, without images. One row = one moment of one demo."""
        root = snapshot_download(self.repo_id, repo_type="dataset", revision=self.revision,
                                 allow_patterns=["data/*", "meta/*"])
        files = sorted(Path(root, "data").rglob("*.parquet"))
        frames = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        # Rows are already in order (demo by demo, frame by frame), but we rely on that below,
        # so make it explicit rather than assume it.
        return frames.sort_values("index").reset_index(drop=True)

    def _build_episode_table(self) -> pd.DataFrame:
        """One row per demo: which task it shows, how long it is, and where its frames are."""
        g = self.frames.groupby("episode_index")
        rows = self.frames.index.to_series().groupby(self.frames["episode_index"])
        eps = pd.DataFrame({
            "task_index": g["task_index"].first(),
            "n_tasks_in_episode": g["task_index"].nunique(),  # sanity check: must be 1
            "length": g.size(),
            "first_row": rows.min(),                          # row range in self.frames
            "last_row": rows.max(),
        })
        eps["seconds"] = eps["length"] / self.fps
        eps["instruction"] = eps["task_index"].map(self.instructions)
        assert (eps["n_tasks_in_episode"] == 1).all(), "a demo switches task midway: dataset is broken"
        return eps.drop(columns="n_tasks_in_episode")

    # ------------------------------------------------------------------ queries
    def episodes_of(self, task: Task) -> pd.DataFrame:
        """The demos of one task. Note: their episode_index values are NOT consecutive, because
        the dataset interleaves tasks (e.g. task 19 owns episodes 399, 405, 410, ...)."""
        return self.episodes[self.episodes["task_index"] == task.task_index]

    def episode(self, episode_index: int) -> EpisodeData:
        """The state and action arrays of one demo."""
        row = self.episodes.loc[episode_index]
        f = self.frames.iloc[row["first_row"]: row["last_row"] + 1]
        return EpisodeData(
            episode_index=episode_index,
            task_index=int(row["task_index"]),
            instruction=row["instruction"],
            state=np.stack(f["observation.state"].to_numpy()).astype(np.float32),
            action=np.stack(f["action"].to_numpy()).astype(np.float32),
        )

    def demo_subset(self, task: Task, n: int | None, seed: int = 0) -> list[int]:
        """Pick n demos of a task for training (n=None: all of them).

        The subsets are NESTED: the 10-demo set is contained in the 25-demo set, which is contained
        in the full set. We shuffle the task's demos once with a fixed seed and take the first n.
        Nesting matters for the data-efficiency curve: if 25 demos beats 10 demos, it is because of
        the 15 extra demos, not because a different random 10 happened to be easier.
        """
        all_eps = self.episodes_of(task).index.to_numpy()
        if n is not None and n > len(all_eps):
            raise ValueError(f"{task.key} has only {len(all_eps)} demos, asked for {n}")
        shuffled = np.random.default_rng(seed).permutation(all_eps)
        return sorted(int(e) for e in shuffled[: n if n is not None else len(all_eps)])
