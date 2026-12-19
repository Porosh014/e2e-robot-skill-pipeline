"""Checking a deployed network against the original: how far its actions are off, and how fast it is.

Used by the export scripts (ONNX vs PyTorch) and the quantise scripts (TensorRT engine vs PyTorch FP32).

    action_error(reference, candidate)   distance between two sets of action chunks
    latency_ms(fn, iters)                median and p99 GPU time of one call
"""

from __future__ import annotations

import numpy as np
import torch

# Actions executed per prediction in every closed-loop evaluation (n_action_steps 10). The first
# EXECUTED_ACTIONS of a chunk reach the robot, so their error matters most. Fixed here on purpose and
# not read from the checkpoint: chunk-20 ACT checkpoints store n_action_steps 20 but were evaluated with 10.
EXECUTED_ACTIONS = 10


def as_numpy(actions) -> np.ndarray:
    """Action chunks as a float32 numpy array, from numpy or a torch tensor on any device."""
    if torch.is_tensor(actions):
        return actions.detach().float().cpu().numpy()
    return np.asarray(actions, dtype=np.float32)


def action_error(reference, candidate, n_executed: int = EXECUTED_ACTIONS) -> dict:
    """How far two sets of action chunks (frames, chunk, action) are apart, in normalised action units.

    mean_abs / max_abs           over every action of every chunk
    exec_mean_abs / exec_p99_abs over the executed actions only (the first n_executed of each chunk)
    gripper_flips_exec / _all    gripper commands (last action number) whose sign differs: open vs close
    exec_actions                 how many executed actions were compared
    """
    reference, candidate = as_numpy(reference), as_numpy(candidate)

    error = np.abs(reference - candidate)
    executed = error[:, :n_executed]

    gripper_flipped = np.sign(reference[..., -1]) != np.sign(candidate[..., -1])
    flipped_executed = gripper_flipped[:, :n_executed]

    return dict(
        mean_abs=float(error.mean()),
        max_abs=float(error.max()),
        exec_mean_abs=float(executed.mean()),
        exec_p99_abs=float(np.quantile(executed, 0.99)),
        gripper_flips_exec=int(flipped_executed.sum()),
        gripper_flips_all=int(gripper_flipped.sum()),
        exec_actions=int(flipped_executed.size),
    )


def latency_ms(fn, iters: int, warmup: int = 30) -> dict:
    """Median and 99th-percentile time of fn() on the GPU, in ms.

    The first `warmup` calls are not timed: they are slow (lazy initialisation, GPU clocks ramping up).
    Each call is timed with CUDA events, so the GPU work is measured, not just the Python launch.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))

    return dict(median=round(float(np.median(times)), 3), p99=round(float(np.quantile(times, 0.99)), 3))
