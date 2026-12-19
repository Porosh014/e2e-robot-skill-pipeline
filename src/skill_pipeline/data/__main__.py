"""The smallest example of how tasks.py and data/libero.py fit together.

    python -m skill_pipeline.data

    tasks.py         WHAT the experiment studies. Pure definitions, no data: 8 Task records.
    data/libero.py   HOW to read the dataset. Knows nothing about the experiment's choices.

    The bridge is one number: Task.task_index. LiberoData's queries take a Task and filter the
    dataset's rows by that task_index.

        Task("object_cream_cheese", "libero_object", sim_id=1)
          │  .task_index  → 22         (looked up in SUITE_TASK_INDEX)
          ▼
        LiberoData.episodes_of(task)   → the 45 demo rows whose task_index == 22
        LiberoData.demo_subset(task,10)→ 10 of those episode ids, for training
        LiberoData.episode(id)         → one demo's state / action arrays

    Then data/torch_dataset.py turns chosen demos into what a model trains on:

        make_dataset(ids)              → one sample per frame: observation at t + the next chunk of actions
"""

import torch

from skill_pipeline.data.libero import LiberoData
from skill_pipeline.data.torch_dataset import DEFAULT_CHUNK_SIZE, make_dataset
from skill_pipeline.tasks import get_task

# 1. tasks.py: pick a task by name. No dataset involved yet.
task = get_task("object_cream_cheese")
print(f"task  {task.key}: simulator id ({task.suite}, {task.sim_id}) -> dataset task_index {task.task_index}")

# 2. data/libero.py: load the dataset once (numbers only, a few seconds).
data = LiberoData()

# 3. the bridge: every query takes the Task and uses its task_index.
demos = data.episodes_of(task)
print(f"demos {len(demos)} demos of \"{data.instructions[task.task_index]}\"")

train_ids = data.demo_subset(task, n=10)
print(f"train on 10 of them: episodes {train_ids}")

ep = data.episode(train_ids[0])
print(f"one   episode {ep.episode_index}: state {ep.state.shape}, action {ep.action.shape}, {ep.length / data.fps:.1f} s")

# 4. data/torch_dataset.py: those 10 demos as a training dataset, and one sample, key by key.
dataset = make_dataset(train_ids)
print(f"\ndataset {dataset.num_episodes} demos -> {len(dataset):,} samples (one per frame)")
sample = dataset[0]
for key, value in sample.items():
    if isinstance(value, torch.Tensor):
        print(f"   {key:28s} {str(tuple(value.shape)):16s} {str(value.dtype)}")
    else:
        print(f"   {key:28s} {type(value).__name__:16s} \"{value}\"")

# 5. the end of a demo: fewer than chunk_size real actions are left, the rest is padding (ignored by the loss).
demo_length = int(data.episodes.loc[int(sample["episode_index"]), "length"])
print(f"\nend of demo {int(sample['episode_index'])} ({demo_length} frames), chunk of {DEFAULT_CHUNK_SIZE} actions:")
for t in [0, demo_length - DEFAULT_CHUNK_SIZE, demo_length - 20, demo_length - 1]:
    padded = int(dataset[t]["action_is_pad"].sum())
    print(f"   frame {t:3d}: {padded:2d} of the actions are padding (real actions left: {demo_length - t})")
