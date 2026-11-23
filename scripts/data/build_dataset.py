"""Build the training datasets and look at what they contain.

    python scripts/data/build_dataset.py

    1. a SPECIALIST dataset: 10 demos of one task
    2. one sample from it, key by key
    3. the end of a demo, where action_is_pad switches on
    4. a GENERALIST dataset: all demos of all 8 tasks
    5. a DataLoader batch, and how fast batches come out (video decoding is the usual bottleneck)
"""

from __future__ import annotations

import time

import torch

from skill_pipeline.data.libero import LiberoData
from skill_pipeline.data.torch_dataset import DEFAULT_CHUNK_SIZE, episodes_for, make_dataset
from skill_pipeline.tasks import EXPERIMENT_TASKS, get_task


def describe(name: str, ds, data: LiberoData) -> None:
    task_ids = sorted({int(i) for i in ds.hf_dataset.with_format("numpy")["task_index"]})
    print(f"   {name}: {ds.num_episodes} demos, {len(ds):,} samples (one per frame), {len(task_ids)} task(s)")
    for i in task_ids:
        print(f"      task_index {i:2d}: {data.instructions[i]}")


def main():
    data = LiberoData()

    print("1. specialist dataset: 10 demos of object_cream_cheese")
    task = get_task("object_cream_cheese")
    spec = make_dataset(episodes_for(data, [task], n_demos=10))
    describe("specialist", spec, data)

    print(f"\n2. one sample (sample 0 = first frame of demo {int(spec[0]['episode_index'])})")
    s = spec[0]
    for k, v in s.items():
        if isinstance(v, torch.Tensor):
            rng = f"range [{v.float().min():.2f}, {v.float().max():.2f}]" if v.numel() > 1 else f"= {v.item()}"
            print(f"   {k:28s} {str(tuple(v.shape)):16s} {str(v.dtype):15s} {rng}")
        else:
            print(f"   {k:28s} {type(v).__name__:16s} \"{v}\"")

    ep_len = int(data.episodes.loc[int(s["episode_index"]), "length"])
    print(f"\n3. the end of that demo ({ep_len} frames): how many of the {DEFAULT_CHUNK_SIZE} future actions are padding")
    for t in [0, ep_len - DEFAULT_CHUNK_SIZE, ep_len - 20, ep_len - 1]:
        x = spec[t]
        print(f"   frame {t:3d}: {int(x['action_is_pad'].sum()):2d} padded   "
              f"(real future actions left in the demo: {ep_len - t})")

    print("\n4. generalist dataset: all demos of all 8 tasks")
    gen = make_dataset(episodes_for(data, EXPERIMENT_TASKS, n_demos=None))
    describe("generalist", gen, data)

    print("\n5. a DataLoader batch from the generalist dataset (batch 32, 8 worker processes)")
    loader = torch.utils.data.DataLoader(gen, batch_size=32, shuffle=True, num_workers=8)
    it = iter(loader)
    batch = next(it)
    for k in ["observation.images.image", "observation.state", "action", "action_is_pad"]:
        print(f"   {k:28s} {tuple(batch[k].shape)}")
    print(f"   task                         list of {len(batch['task'])} strings, e.g. \"{batch['task'][0]}\"")
    t0, n = time.perf_counter(), 20
    for _ in range(n):
        next(it)
    dt = (time.perf_counter() - t0) / n
    print(f"   {dt * 1000:.0f} ms per batch -> {32 / dt:.0f} samples/s from the loader")


if __name__ == "__main__":
    main()
