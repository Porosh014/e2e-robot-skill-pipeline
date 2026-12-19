"""The LIBERO tasks this experiment uses.

Every task has two ids, and mixing them up is a classic silent bug:

    task_index   the dataset's number for the task (0..39), stored on every frame of lerobot/libero.
                 Used when TRAINING: "give me the demos of task 22".
    suite+sim_id the simulator's name for the task, e.g. ("libero_object", 1).
                 Used when EVALUATING: "build the scene of libero_object task 1".

A specialist trained on task_index 22 must be evaluated on libero_object / 1. Evaluating it on
libero_object / 22 would crash, and on another suite's task 1 would quietly give ~0%.
"""

from __future__ import annotations

from dataclasses import dataclass

# Dataset task_index values of each suite, listed in the simulator's task order:
# position i in the list = simulator task id i. Checked against libero.libero.benchmark.
SUITE_TASK_INDEX: dict[str, list[int]] = {
    "libero_spatial": [34, 37, 38, 35, 31, 32, 30, 33, 36, 39],
    "libero_object": [24, 22, 26, 23, 21, 28, 27, 25, 29, 20],
    "libero_goal": [19, 17, 14, 12, 18, 15, 13, 16, 10, 11],
    "libero_10": [5, 7, 3, 8, 0, 9, 1, 4, 6, 2],
}


@dataclass(frozen=True)
class Task:
    """One task of the experiment, with both of its ids and why it was chosen."""

    key: str          # short name used in file and run names, e.g. "object_cream_cheese"
    suite: str        # simulator suite, e.g. "libero_object"
    sim_id: int       # simulator task id inside that suite
    challenge: str    # what this task is meant to stress

    @property
    def task_index(self) -> int:
        """The dataset's id for this task, looked up from the suite table."""
        return SUITE_TASK_INDEX[self.suite][self.sim_id]


# Two tasks per suite, each pair chosen to stress one challenge (see the selection criteria):
#   goal     same start image and object, only the target word differs -> does the model read?
#   spatial  two descriptions that both mention the ramekin             -> spatial grounding
#   object   two small boxes                                             -> object recognition
#   10       two sub-tasks each, one with a stove knob                    -> long horizon
# All have >= 41 demos, so a 10 / 25 / all data-efficiency curve is possible.
EXPERIMENT_TASKS: list[Task] = [
    Task("goal_bowl_stove", "libero_goal", 1, "language: same scene and object, target 'stove'"),
    Task("goal_bowl_plate", "libero_goal", 8, "language: same scene and object, target 'plate'"),
    Task("spatial_between", "libero_spatial", 0, "spatial grounding: bowl between plate and ramekin"),
    Task("spatial_next_ramekin", "libero_spatial", 1, "spatial grounding: bowl next to the ramekin"),
    Task("object_cream_cheese", "libero_object", 1, "object recognition: small box (cream cheese)"),
    Task("object_butter", "libero_object", 6, "object recognition: small box (butter)"),
    Task("long_stove_moka", "libero_10", 2, "long horizon: turn knob, then pick and place"),
    Task("long_soup_cheese", "libero_10", 7, "long horizon: two pick-and-places in a row"),
]


TASK_KEYS: list[str] = [t.key for t in EXPERIMENT_TASKS]


def get_task(key: str) -> Task:
    """The experiment task with this key, e.g. get_task("object_butter")."""
    for t in EXPERIMENT_TASKS:
        if t.key == key:
            return t
    raise KeyError(f"unknown task {key!r}; choose from {[t.key for t in EXPERIMENT_TASKS]}")


if __name__ == "__main__":
    # The task keys, one per line, for shell scripts:  TASKS=($(python -m skill_pipeline.tasks))
    print("\n".join(TASK_KEYS))
