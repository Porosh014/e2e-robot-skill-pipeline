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
"""

from skill_pipeline.data.libero import LiberoData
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
