"""Make lower-precision TensorRT engines of an exported SmolVLA model, and compare them with PyTorch.

    python scripts/deploy/quantise_smolvla.py \
        --export-dir outputs/deploy/smolvla_8tasks_alldemos_chunk50_seed0_run5_060000

The export (scripts/deploy/export_smolvla_onnx.py) gives two FP32 networks: prefix.onnx (vision encoder +
VLM language layers, run once per prediction) and expert.onnx (action expert, run 10 times). A precision
plan says which precision each of the two gets (skill_pipeline.deploy.smolvla_precision.PLANS):
    fp16    both networks FP16 (inputs and outputs stay FP32), except FP32_SCOPES: the RMSNorm of the
            VLM language layers stays FP32, because the image tokens overflow FP16 there

Steps for every plan:
    1. ONNX variants     per network, convert all types to FP16 except FP32_SCOPES (modelopt autocast)
    2. TensorRT engines  built from those files (TensorRT 11: the precision comes from the file)
    3. actions           full 10-step predictions on held-out frames, each from a fixed starting noise,
                         compared with two PyTorch references:
                           pytorch_fp32   the most exact arithmetic of the trained model
                           pytorch_bf16   the model as it was trained and evaluated closed loop (85.5%)
                         plus, for scale, how much the actions change with a different starting noise
    4. latency           prefix, one expert step, and a whole prediction; median and 99th percentile on
                         this GPU (desktop numbers, not Jetson)

Errors are in normalised action units over the 7 real action numbers. Results go to <export-dir>/<plan>/
and <export-dir>/quantise_results.json (results of plans not rebuilt this time are kept).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import torch  # noqa: E402

from skill_pipeline.checkpoints import load_policy  # noqa: E402
from skill_pipeline.deploy.smolvla_export import (  # noqa: E402
    EXPERT_INPUTS, EXPERT_OUTPUTS, PREFIX_INPUTS, PREFIX_OUTPUTS, SmolVLAExpertStep, SmolVLAPrefix, as_named,
    pin_vision_position_ids, real_inputs, sample_actions)
from skill_pipeline.deploy.smolvla_precision import FP32_SCOPES, PLANS, fp32_nodes  # noqa: E402
from skill_pipeline.deploy.trt_engine import TRTRunner, build_engine  # noqa: E402

NETWORKS = ["prefix", "expert"]
N_EXEC = 10     # actions executed per prediction (n_action_steps)
N_ACTION = 7    # real action numbers; the network pads to 32


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", type=Path, default=Path("outputs/deploy/smolvla_8tasks_alldemos_chunk50_seed0_run5_060000"))
    p.add_argument("--plans", nargs="+", default=list(PLANS), choices=list(PLANS))
    p.add_argument("--eval-frames", type=int, default=32)
    p.add_argument("--latency-iters", type=int, default=50, help="whole predictions timed (each = 1 prefix + 10 steps)")
    return p.parse_args()


# ============================================================================ ONNX variants
def to_fp16(src: Path, out: Path, keep_fp32: list[str]) -> None:
    """All float tensors of one network to FP16, except the nodes in keep_fp32.

    Inputs and outputs stay FP32: the cache passes between the two engines in FP32, so each network's
    precision can be chosen on its own.
    """
    from modelopt.onnx.autocast import convert_to_f16

    exclude = [f"^{name}$" for name in keep_fp32] or None    # exact names (modelopt uses re.match)
    model = convert_to_f16(onnx.load(str(src)), keep_io_types=True, nodes_to_exclude=exclude)
    onnx.save(model, str(out), save_as_external_data=True, location=out.name + ".data")


# ============================================================================ measurements
def predict_all(prefix, expert_step, frames, noises, num_steps: int) -> torch.Tensor:
    """Action chunks (frames, chunk, 7) for every frame, each from its own fixed starting noise."""
    chunks = []
    for frame, noise in zip(frames, noises):
        chunk = sample_actions(prefix, expert_step, frame, noise.clone(), num_steps)
        chunks.append(chunk[0, :, :N_ACTION].float().cpu())
    return torch.stack(chunks)


def compare(ref: torch.Tensor, got: torch.Tensor) -> dict:
    """Distance between two sets of action chunks, overall and on the executed actions."""
    d = (ref - got).abs()
    executed = d[:, :N_EXEC]
    flips = torch.sign(ref[:, :N_EXEC, -1]) != torch.sign(got[:, :N_EXEC, -1])
    return dict(mean_abs=float(d.mean()), max_abs=float(d.max()), exec_mean_abs=float(executed.mean()),
                exec_p99_abs=float(torch.quantile(executed.flatten(), 0.99)),
                gripper_flips_exec=int(flips.sum()), exec_actions=int(flips.numel()))


def latency_ms(fn, iters: int) -> dict:
    """Median and 99th-percentile time of fn() on the GPU, after a warm-up."""
    for _ in range(5):             # the first calls are slow (lazy initialisation, clocks ramping up)
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return dict(median=round(float(np.median(times)), 3), p99=round(float(np.quantile(times, 0.99)), 3))


def network_latencies(prefix, expert_step, frame, noise, num_steps: int, iters: int) -> dict:
    """Latency of the prefix network, of one expert step, and of a whole prediction."""
    cache = prefix(**frame)
    step_inputs = dict(x_t=noise, timestep=torch.ones(1, device=noise.device), **cache)
    return {
        "prefix": latency_ms(lambda: prefix(**frame), iters),
        "expert_step": latency_ms(lambda: expert_step(**step_inputs), iters * num_steps),
        "prediction": latency_ms(lambda: sample_actions(prefix, expert_step, frame, noise, num_steps), iters),
    }


def pytorch_networks(model):
    """The two PyTorch wrappers, callable like the engines."""
    return (as_named(SmolVLAPrefix(model).eval(), PREFIX_INPUTS, PREFIX_OUTPUTS),
            as_named(SmolVLAExpertStep(model).eval(), EXPERT_INPUTS, EXPERT_OUTPUTS))


def pytorch_references(ckpt: Path, frames, noises, other_noises, iters: int) -> tuple[dict, dict, int]:
    """Actions + latency of PyTorch bf16 (as evaluated) and actions of PyTorch FP32 (exact arithmetic).

    Returns (actions per reference, results to store, num_steps).
    """
    policy, _, _ = load_policy(ckpt, "cuda")
    model, num_steps = policy.model, policy.config.num_steps
    trained_dtype = model.vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding.weight.dtype
    pin_vision_position_ids(model, trained_dtype)     # same as the export; leaves the bf16 model unchanged

    actions, results = {}, {}
    with torch.inference_mode():
        prefix, expert_step = pytorch_networks(model)
        actions["pytorch_bf16"] = predict_all(prefix, expert_step, frames, noises, num_steps)
        results["pytorch_bf16"] = dict(latency_ms=network_latencies(prefix, expert_step, frames[0], noises[0],
                                                                    num_steps, iters))
        model.float()
        prefix, expert_step = pytorch_networks(model)
        actions["pytorch_fp32"] = predict_all(prefix, expert_step, frames, noises, num_steps)
        actions["other_noise"] = predict_all(prefix, expert_step, frames, other_noises, num_steps)
    del policy, model
    torch.cuda.empty_cache()
    return actions, results, num_steps


# ============================================================================ main
def main():
    a = parse_args()
    exp = json.loads((a.export_dir / "export.json").read_text())
    ckpt = Path(exp["checkpoint"])
    print(f"export {a.export_dir}  (checkpoint {ckpt})\n")

    frames = [{k: v.cuda() for k, v in f.items()} for f in real_inputs(ckpt, a.eval_frames, seed=1)]
    generator = torch.Generator(device="cuda").manual_seed(0)
    noise_shape = (1, exp["chunk_size"], exp["max_action_dim"])
    noises = [torch.randn(noise_shape, device="cuda", generator=generator) for _ in frames]
    other_noises = [torch.randn(noise_shape, device="cuda", generator=generator) for _ in frames]
    print(f"{len(frames)} evaluation frames (all 8 tasks), each with a fixed starting noise")

    # references
    actions, results, num_steps = pytorch_references(ckpt, frames, noises, other_noises, a.latency_iters)
    fp32 = actions["pytorch_fp32"]
    results["pytorch_bf16"]["vs_fp32"] = compare(fp32, actions["pytorch_bf16"])
    results["other_noise"] = dict(vs_fp32=compare(fp32, actions["other_noise"]),
                                  note="FP32 with a different starting noise: the spread from sampling alone")
    lat = results["pytorch_bf16"]["latency_ms"]
    print(f"PyTorch bf16 (as evaluated): prediction {lat['prediction']['median']:.1f} ms median "
          f"(prefix {lat['prefix']['median']:.1f}, expert step {lat['expert_step']['median']:.2f})")

    for plan in a.plans:
        plan_dir = a.export_dir / plan
        plan_dir.mkdir(exist_ok=True)
        print(f"\n=== {plan}: {PLANS[plan]}")

        # 1 + 2. ONNX variant and engine per network
        builds = {}
        for net in NETWORKS:
            src = a.export_dir / exp["networks"][net]
            variant, engine = plan_dir / f"{net}.onnx", plan_dir / f"{net}.engine"
            keep_fp32 = fp32_nodes(onnx.load(str(src), load_external_data=False), net)
            t0 = time.perf_counter()
            if PLANS[plan][net] == "fp16":
                to_fp16(src, variant, keep_fp32)
            else:
                raise ValueError(f"unknown precision {PLANS[plan][net]!r} for {net}")
            prep_s = round(time.perf_counter() - t0, 1)
            builds[net] = dict(precision=PLANS[plan][net], fp32_scopes=FP32_SCOPES[net], fp32_nodes=len(keep_fp32),
                               onnx_prep_s=prep_s, **build_engine(variant, engine))
            print(f"    {net}: {len(keep_fp32)} nodes kept FP32, ONNX variant {prep_s}s, engine built in "
                  f"{builds[net]['build_s']}s, {builds[net]['engine_mb']} MB")

        # 3 + 4. actions and latency
        prefix, expert_step = TRTRunner(plan_dir / "prefix.engine"), TRTRunner(plan_dir / "expert.engine")
        with torch.inference_mode():
            got = predict_all(prefix, expert_step, frames, noises, num_steps)
            plan_lat = network_latencies(prefix, expert_step, frames[0], noises[0], num_steps, a.latency_iters)
        results[plan] = dict(networks=builds, vs_fp32=compare(fp32, got),
                             vs_bf16=compare(actions["pytorch_bf16"], got), latency_ms=plan_lat)
        e = results[plan]["vs_fp32"]
        print(f"    vs FP32: executed-action error {e['exec_mean_abs']:.4f} (p99 {e['exec_p99_abs']:.4f}), "
              f"gripper flips {e['gripper_flips_exec']}/{e['exec_actions']}")
        print(f"    latency: prediction {plan_lat['prediction']['median']:.1f} ms median "
              f"(prefix {plan_lat['prefix']['median']:.2f}, expert step {plan_lat['expert_step']['median']:.2f})")
        del prefix, expert_step
        torch.cuda.empty_cache()

    # save, keeping the results of plans not rebuilt this time
    meta = dict(export=str(a.export_dir), checkpoint=str(ckpt), eval_frames=len(frames), num_steps=num_steps,
                gpu=torch.cuda.get_device_name(0),
                note="errors in normalised action units (7 action numbers); executed = first 10 of the chunk; "
                     "latency = the networks only (+ the Python loop), batch 1, this GPU")
    res_file = a.export_dir / "quantise_results.json"
    old = json.loads(res_file.read_text())["results"] if res_file.exists() else {}
    res_file.write_text(json.dumps(dict(meta=meta, results={**old, **results}), indent=2))

    print_table(results, a.plans)
    print(f"\nwrote {res_file}")


def print_table(results: dict, plans: list[str]) -> None:
    """Every reference and plan: action error vs FP32 and latency."""
    print(f"\n{'':14s} {'exec err vs fp32':>17s} {'p99':>7s} {'flips':>6s} {'prediction ms':>14s} {'prefix ms':>10s} {'step ms':>8s}")
    for name in ["other_noise", "pytorch_bf16", *plans]:
        r = results[name]
        e = r["vs_fp32"]
        row = f"{name:14s} {e['exec_mean_abs']:17.4f} {e['exec_p99_abs']:7.4f} {e['gripper_flips_exec']:6d}"
        if "latency_ms" in r:
            lt = r["latency_ms"]
            row += (f" {lt['prediction']['median']:14.1f} {lt['prefix']['median']:10.2f} "
                    f"{lt['expert_step']['median']:8.2f}")
        print(row)


if __name__ == "__main__":
    main()
