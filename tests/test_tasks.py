"""The experiment's task definitions agree with the dataset and with the simulator.

Training reads demos by dataset task_index; evaluation starts scenes by simulator id (suite, sim_id).
tasks.py maps one to the other. If that mapping were wrong, a policy would be trained on one task and
evaluated on another, and nothing would crash. These tests catch that.

Needs the lerobot/libero numbers (downloaded on first use) and the LIBERO package; no GPU, no rendering.
"""

from __future__ import annotations

import pytest

from skill_pipeline.data.libero import LiberoData
from skill_pipeline.tasks import EXPERIMENT_TASKS, SUITE_TASK_INDEX


@pytest.fixture(scope="module")
def data() -> LiberoData:
    """The dataset's tables, loaded once for all tests in this file (a few seconds)."""
    return LiberoData()


def test_task_index_table_matches_the_simulator(data):
    """SUITE_TASK_INDEX, all 40 entries: the dataset's instruction for task_index equals the instruction
    the simulator gives (suite, sim id). Every experiment task's two ids come from this table."""
    from libero.libero import benchmark

    suites = benchmark.get_benchmark_dict()
    for suite, task_indices in SUITE_TASK_INDEX.items():
        simulator = suites[suite]()
        for sim_id, task_index in enumerate(task_indices):
            in_simulator = simulator.get_task(sim_id).language
            assert data.instructions[task_index] == in_simulator, f"{suite} sim id {sim_id}"


def test_demo_subsets_are_nested(data):
    """The 10-demo set lies inside the 25-demo set, which lies inside all demos: a data-efficiency curve
    then only ever adds demos, it never swaps them."""
    for task in EXPERIMENT_TASKS:
        ten, twenty_five, everything = (set(data.demo_subset(task, n)) for n in (10, 25, None))
        assert ten <= twenty_five <= everything, task.key
        assert (len(ten), len(twenty_five)) == (10, 25), task.key
