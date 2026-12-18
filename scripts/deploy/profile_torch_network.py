"""Where does a policy's inference time go? Times named SECTIONS of a PyTorch network (not single layers).

    python scripts/deploy/profile_torch_network.py --config configs/deploy/profile_smolvla.json
    python scripts/deploy/profile_torch_network.py --config configs/deploy/profile_act.json --batch-size 32

Everything comes from the config file. Keys starting with '_' are comments; a missing or unknown key is
an error.
    checkpoint   a .../pretrained_model folder, ACT or SmolVLA (the type is read from the checkpoint)
    device       "cuda" or "cpu"
    inputs       n_frames real frames, taken from n_demos of the run's own demos (spread over all of them,
                 so a generalist's frames cover all its tasks); seed picks the frames
    timing       warmup (predictions not counted), iters (measured predictions), batch_size
    sections     what to time, a list of
                   name     label in the report
                   call     dotted path from the policy to a method or nn.Module, e.g. "model.denoise_step"
                   when     {} = every call; {"fill_kv_cache": true} = only calls with that argument value
                   within   null, or the name of the section this one runs inside. Only sections with
                            within = null are added up, so "rest" is never counted twice.
                   params   module paths whose weights belong to the section; [] = the call's own module
    out          output folder; null = outputs/deploy/profile/<run>_<step>_bs<batch>/ (never overwrites)

One measured prediction = policy.predict_action_chunk(batch) on an already pre-processed frame, the call
evaluation makes once per chunk. Pre-processing (normalising, and for SmolVLA tokenising the instruction)
is timed separately.

Batch 1 and a large batch answer different questions:
    batch 1    the latency the robot sees with this PyTorch code. A section's share grows with how MANY
               small operations it launches (Python + kernel-launch cost), not with its arithmetic.
    batch 32   the GPU is saturated, so a section's share is its share of the ARITHMETIC: what remains
               once an engine (TensorRT, CUDA graphs) removes the launch cost, and what INT8 can speed up.

Writes profile.json and a copy of the config to the output folder, and prints a table.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from skill_pipeline.checkpoints import load_policy  # noqa: E402
from skill_pipeline.deploy.profiling import Clock, SectionTimer, weight_summary  # noqa: E402
from skill_pipeline.utils import unique_dir  # noqa: E402

# The keys each part of the config must have (comments starting with '_' are ignored).
CONFIG_KEYS = ["checkpoint", "device", "inputs", "timing", "sections", "out"]
INPUT_KEYS = ["n_frames", "n_demos", "seed"]
TIMING_KEYS = ["warmup", "iters", "batch_size"]
SECTION_KEYS = ["name", "call", "when", "within", "params"]


# ============================================================================ config
def without_comments(d: dict) -> dict:
    """The dict without its '_comment' keys."""
    return {k: v for k, v in d.items() if not k.startswith("_")}


def check_keys(where: str, given: dict, expected: list[str]) -> None:
    """Stop with a clear message if a key is missing or unknown (a typo would otherwise be ignored)."""
    missing = set(expected) - set(given)
    unknown = set(given) - set(expected)
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")


def load_config(path: Path, batch_size: int | None) -> dict:
    """Read the config file, check every key, and apply --batch-size if given."""
    cfg = without_comments(json.loads(path.read_text()))
    check_keys("config", cfg, CONFIG_KEYS)

    cfg["inputs"] = without_comments(cfg["inputs"])
    cfg["timing"] = without_comments(cfg["timing"])
    cfg["sections"] = [without_comments(s) for s in cfg["sections"]]
    check_keys("config.inputs", cfg["inputs"], INPUT_KEYS)
    check_keys("config.timing", cfg["timing"], TIMING_KEYS)

    names = [s.get("name") for s in cfg["sections"]]
    if len(set(names)) != len(names):
        raise ValueError(f"section names must be unique: {names}")
    for s in cfg["sections"]:
        check_keys(f"section {s.get('name')!r}", s, SECTION_KEYS)
        if s["within"] is not None and s["within"] not in names:
            raise ValueError(f"section {s['name']!r}: within = {s['within']!r} is not a section name")

    if batch_size is not None:
        cfg["timing"]["batch_size"] = batch_size
    return cfg


# ============================================================================ inputs
def load_frames(checkpoint: Path, chunk_size: int, n_frames: int, n_demos: int, seed: int):
    """Real frames from the demos the checkpoint was trained on, as the simulator would give them.

    The demos are spread evenly over the run's demo list (for the generalist: over all 8 tasks).
    Returns (frames, demo ids). Each frame holds both camera images, the state and the instruction,
    with a batch dimension of 1, not yet pre-processed.
    """
    from skill_pipeline.data.torch_dataset import make_dataset

    run_dir = checkpoint.resolve().parents[2]                # .../<run>/checkpoints/<step>/pretrained_model
    run_demos = json.loads((run_dir / "run.json").read_text())["episodes"]
    n_demos = min(n_demos, len(run_demos))
    positions = np.linspace(0, len(run_demos) - 1, n_demos).astype(int)
    demos = sorted({run_demos[i] for i in positions})

    dataset = make_dataset(demos, chunk_size, fps=10)
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(dataset), size=min(n_frames, len(dataset)), replace=False)

    frames = []
    for i in sorted(picked.tolist()):
        sample = dataset[i]
        frame = {k: v.unsqueeze(0) for k, v in sample.items() if k.startswith("observation.")}
        frame["task"] = [sample["task"]]                     # the instruction (ACT ignores it)
        frames.append(frame)
    return frames, demos


def repeat_frame(batch: dict, n: int) -> dict:
    """The same pre-processed frame n times along the batch dimension (for profiling at batch n)."""
    if n == 1:
        return batch
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == 1:
            out[key] = value.expand(n, *value.shape[1:]).contiguous()
        elif isinstance(value, list) and len(value) == 1:
            out[key] = value * n
        else:
            out[key] = value
    return out


# ============================================================================ measure
def measure(policy, preprocessor, frames: list[dict], sections: list[dict], timing: dict, device: str) -> dict:
    """Run warm-up + measured predictions and record the time of the whole network and of every section.

    Returns the raw measurements of the measured predictions (warm-up ones are dropped):
        network_ms      [ms per prediction]
        preprocess_ms   [ms per prediction]
        calls           {section: [ms of every single call]}
        per_prediction  {section: [(number of calls, total ms) per prediction]}
    """
    clock = Clock(device)
    timer = SectionTimer(policy, sections, clock)
    if clock.cuda:
        torch.cuda.reset_peak_memory_stats()

    raw = {"network_ms": [], "preprocess_ms": [], "calls": defaultdict(list), "per_prediction": defaultdict(list)}
    for it in range(timing["warmup"] + timing["iters"]):
        frame = frames[it % len(frames)]

        # pre-processing (CPU work + copy to the GPU)
        clock.sync()
        t0 = time.perf_counter()
        batch = preprocessor(dict(frame))
        clock.sync()
        preprocess_ms = (time.perf_counter() - t0) * 1e3
        batch = repeat_frame(batch, timing["batch_size"])

        # the network. predict_action_chunk always runs the network (unlike select_action, it never
        # reads the policy's queue of planned actions), so no policy.reset() is needed between calls.
        start = clock.mark()
        policy.predict_action_chunk(batch)
        end = clock.mark()
        clock.sync()
        section_calls = timer.take()

        if it < timing["warmup"]:
            continue
        raw["network_ms"].append(clock.ms(start, end))
        raw["preprocess_ms"].append(preprocess_ms)
        for s in sections:
            ms = section_calls.get(s["name"], [])
            raw["calls"][s["name"]].extend(ms)
            raw["per_prediction"][s["name"]].append((len(ms), sum(ms)))

    timer.remove()
    raw["peak_gpu_memory_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if clock.cuda else None
    return raw


# ============================================================================ summarise
def summarise(policy, sections: list[dict], raw: dict) -> dict:
    """Medians per section and for the whole network, plus each section's weights."""
    network = statistics.median(raw["network_ms"])
    rows = []
    for s in sections:
        counts = [n for n, _ in raw["per_prediction"][s["name"]]]
        if not any(counts):
            raise RuntimeError(f"section {s['name']!r} ({s['call']}, when {s['when']}) never ran during a "
                               "prediction: wrong path or 'when' value")
        per_prediction = statistics.median([ms for _, ms in raw["per_prediction"][s["name"]]])
        rows.append({
            "name": s["name"], "call": s["call"], "when": s["when"], "within": s["within"],
            "calls_per_prediction": round(statistics.mean(counts), 2),
            "ms_per_call_median": round(statistics.median(raw["calls"][s["name"]]), 3),
            "ms_per_prediction_median": round(per_prediction, 3),
            "share_of_network": round(per_prediction / network, 3),
            "weights": weight_summary(policy, s),
        })

    # time spent outside every top-level section (glue code between them)
    in_sections = sum(r["ms_per_prediction_median"] for r in rows if r["within"] is None)
    return {
        "network_ms": {"median": round(network, 3),
                       "p99": round(float(np.percentile(raw["network_ms"], 99)), 3),
                       "min": round(min(raw["network_ms"]), 3)},
        "rest_ms_median": round(network - in_sections, 3),
        "preprocess_ms_median": round(statistics.median(raw["preprocess_ms"]), 3),
        "peak_gpu_memory_GiB": raw["peak_gpu_memory_GiB"],
        "weights_total_M": round(sum(p.numel() for p in policy.parameters()) / 1e6, 2),
        "sections": rows,
    }


def print_table(summary: dict, batch_size: int) -> None:
    """The summary as a table; nested sections are indented."""
    network = summary["network_ms"]["median"]
    print(f"\n{'section':52s} {'calls':>6s} {'ms/call':>8s} {'ms/pred':>8s} {'share':>6s} {'weights':>18s}")
    for r in summary["sections"]:
        name = ("  " if r["within"] else "") + r["name"]
        w = r["weights"]
        weights = f"{w['params_M']:7.1f}M {'/'.join(w['dtypes'])}" if w else ""
        print(f"{name:52s} {r['calls_per_prediction']:6g} {r['ms_per_call_median']:8.2f} "
              f"{r['ms_per_prediction_median']:8.2f} {r['share_of_network']:6.0%} {weights:>18s}")
    rest = summary["rest_ms_median"]
    print(f"{'rest (not in a top-level section)':52s} {'':6s} {'':8s} {rest:8.2f} {rest / network:6.0%}")
    print(f"{'NETWORK (predict_action_chunk)':52s} {'':6s} {'':8s} {network:8.2f}   100%   "
          f"p99 {summary['network_ms']['p99']:.2f} ms")
    if batch_size > 1:
        print(f"batch {batch_size}: {network / batch_size:.2f} ms per frame (all times above are per call)")
    print(f"pre-processing (CPU, per prediction): {summary['preprocess_ms_median']:.2f} ms;  "
          f"peak GPU memory {summary['peak_gpu_memory_GiB']} GiB")


def save(result: dict, cfg: dict, config_path: Path, checkpoint: Path) -> Path:
    """Write profile.json and a copy of the config to a new output folder."""
    if cfg["out"]:
        out = Path(cfg["out"])
    else:
        run, step = checkpoint.resolve().parents[2].name, checkpoint.resolve().parent.name
        out = Path("outputs/deploy/profile") / f"{run}_{step}_bs{cfg['timing']['batch_size']}"
    out = unique_dir(out)
    out.mkdir(parents=True)
    (out / "profile.json").write_text(json.dumps(result, indent=2))
    (out / "config.json").write_text(config_path.read_text())
    return out


# ============================================================================ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=None, help="overrides timing.batch_size")
    args = p.parse_args()

    cfg = load_config(args.config, args.batch_size)
    checkpoint, device = Path(cfg["checkpoint"]), cfg["device"]
    inputs, timing = cfg["inputs"], cfg["timing"]

    policy, preprocessor, _ = load_policy(checkpoint, device)
    frames, demos = load_frames(checkpoint, policy.config.chunk_size,
                                inputs["n_frames"], inputs["n_demos"], inputs["seed"])
    print(f"{policy.config.type} {checkpoint}\n{len(frames)} frames from {len(demos)} demos; "
          f"{timing['warmup']} warm-up + {timing['iters']} measured predictions on {device}, "
          f"batch {timing['batch_size']}", flush=True)

    torch.manual_seed(inputs["seed"])                        # SmolVLA starts every prediction from noise
    raw = measure(policy, preprocessor, frames, cfg["sections"], timing, device)
    summary = summarise(policy, cfg["sections"], raw)
    print_table(summary, timing["batch_size"])

    result = {
        "checkpoint": str(checkpoint), "policy_type": policy.config.type, "device": device,
        "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None, "torch": torch.__version__,
        "demos": demos, "n_frames": len(frames), **timing, **summary,
    }
    out = save(result, cfg, args.config, checkpoint)
    print(f"\nwrote {out}/profile.json")


if __name__ == "__main__":
    main()
