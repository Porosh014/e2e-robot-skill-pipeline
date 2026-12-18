"""Make FP16 and INT8 TensorRT engines of an exported ACT model, and compare them with FP32.

    python scripts/deploy/quantise_act.py \
        --export-dir outputs/deploy/act_object_cream_cheese_alldemos_seed0_030000

Precision plans (skill_pipeline.deploy.precision.PLANS; the groups are G1..G10 from docs/act_quantisation.html):
    fp16           everything FP16, the baseline every INT8 plan is compared against
    int8_planned   INT8 on the groups we expected to be safe (G1 stem+layer1, G3 layer3, G6 encoder
                   attention, G7 encoder FFN, G8 decoder cross-attention); everything else FP16.
                   Only weight layers are INT8; attention products (Q.K^T, softmax.V) stay FP16 / FP32
                   because TensorRT 11.5's fused INT8 attention is wrong (precision.int8_nodes)
    int8_all       INT8 on every group, as a reference for "how bad can it get"

Steps for every plan:
    1. ONNX variant      fp16: convert all types to FP16 (modelopt autocast)
                         int8: calibrate on real frames, insert Q/DQ on the plan's layers, rest FP16
                               (modelopt PTQ, explicit quantisation)
                         in every plan the decoder cross-attention stays FP32 when it is not INT8:
                         TensorRT 11.5's fused FP16 kernel computes it wrongly (deploy.precision.FP32_SCOPES)
    2. TensorRT engine   built from that ONNX file (TensorRT 11: precision comes from the file)
    3. actions           vs PyTorch FP32 on held-out frames: errors, gripper sign flips
    4. latency           median and 99th percentile on this GPU (desktop numbers, not Jetson)

Calibration frames come from demos 5-45 of the checkpoint's run; the comparison frames from demos 1-4,
so no demo is used for both. Results go to <export-dir>/<plan>/ and <export-dir>/quantise_results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import torch  # noqa: E402

from skill_pipeline.checkpoints import load_policy  # noqa: E402
from skill_pipeline.deploy.export import INPUT_NAMES, ACTDeployable, real_inputs  # noqa: E402
from skill_pipeline.deploy.precision import FP32_SCOPES, GROUPS, PLANS, fp32_nodes, int8_nodes, node_groups  # noqa: E402
from skill_pipeline.deploy.trt_engine import TRTRunner, build_engine  # noqa: E402

N_EXEC = 10  # actions actually executed per prediction with n_action_steps 10


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", type=Path, default=Path("outputs/deploy/act_object_cream_cheese_alldemos_seed0_030000"))
    p.add_argument("--plans", nargs="+", default=list(PLANS), choices=list(PLANS))
    p.add_argument("--calib-frames", type=int, default=256)
    p.add_argument("--eval-frames", type=int, default=64)
    p.add_argument("--calib-method", default="entropy", choices=["entropy", "max"],
                   help="how INT8 ranges are chosen from the calibration frames")
    p.add_argument("--latency-iters", type=int, default=300)
    return p.parse_args()


# ----------------------------------------------------------------------------- ONNX variants
def to_fp16(src: Path, out: Path, keep_fp32: list[str]) -> None:
    """All float tensors to FP16, except the nodes in keep_fp32 (see deploy.precision.FP32_SCOPES). I/O stays FP32."""
    from modelopt.onnx.autocast import convert_to_f16

    model = convert_to_f16(onnx.load(str(src)), keep_io_types=True, nodes_to_exclude=[f"^{n}$" for n in keep_fp32])
    onnx.save(model, str(out))


def make_int8(fp32_onnx: Path, out: Path, nodes: list[str], keep_fp32: list[str], calib: dict[str, np.ndarray],
              method: str) -> None:
    """Calibrate + insert INT8 Q/DQ markers on `nodes` (graph stays FP32), then the same FP16 conversion as
    the fp16 plan. Two steps instead of modelopt's built-in FP16 option, so keep_fp32 applies to every plan."""
    import modelopt.onnx.quantization as moq

    qdq_fp32 = out.with_name(out.stem + "_qdq_fp32.onnx")
    moq.quantize(str(fp32_onnx), quantize_mode="int8", calibration_data=calib, calibration_method=method,
                 nodes_to_quantize=[f"^{n}$" for n in nodes],   # exact names (modelopt uses re.match)
                 high_precision_dtype="fp32", calibration_eps=["cuda:0", "cpu"], output_path=str(qdq_fp32),
                 log_level="WARNING",
                 # modelopt skips MatMuls whose output has a dimension of 1 ("GEMV", no tensor cores). ACT's
                 # attention runs sequence-first, so at batch 1 every Q/K/V projection outputs (tokens, 1, 512)
                 # and would be skipped although it is a full 130x512x512 GEMM.
                 enable_gemv_detection_for_trt=False)
    to_fp16(qdq_fp32, out, keep_fp32)
    qdq_fp32.unlink()


def qdq_summary(onnx_path: Path, groups: dict[str, str]) -> dict:
    """Which groups actually got INT8 markers: count quantised Conv/MatMul/Gemm per group."""
    m = onnx.load(str(onnx_path), load_external_data=False)
    producers = {o: n for n in m.graph.node for o in n.output}

    def from_dq(t: str) -> bool:      # DequantizeLinear -> (Cast ->) layer: the FP16 step may insert a Cast
        p = producers.get(t)
        while p is not None and p.op_type == "Cast":
            p = producers.get(p.input[0])
        return p is not None and p.op_type == "DequantizeLinear"

    per_group = Counter(groups[n.name] for n in m.graph.node if n.name in groups and any(map(from_dq, n.input)))
    return dict(sorted(per_group.items(), key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 99))


# ----------------------------------------------------------------------------- measurements
def compare(ref: np.ndarray, got: np.ndarray) -> dict:
    d = np.abs(ref - got)
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()), exec_mean_abs=float(d[:, :N_EXEC].mean()),
                exec_p99_abs=float(np.quantile(d[:, :N_EXEC], 0.99)),
                gripper_flips_exec=int((np.sign(ref[:, :N_EXEC, -1]) != np.sign(got[:, :N_EXEC, -1])).sum()),
                exec_actions=int(ref[:, :N_EXEC].shape[0] * N_EXEC))


def latency_ms(fn, iters: int) -> dict:
    for _ in range(30):            # warm-up: the first calls are slow (lazy initialisation, clocks ramping up)
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return dict(median=round(float(np.median(times)), 3), p99=round(float(np.quantile(times, 0.99)), 3))


def main():
    a = parse_args()
    exp = json.loads((a.export_dir / "export.json").read_text())
    fp32_onnx = a.export_dir / exp["onnx"]
    ckpt = Path(exp["checkpoint"])
    print(f"model {fp32_onnx}  (checkpoint {ckpt})\n")

    # frames: calibration (demos 5..) and evaluation (demos 1-4) never share a demo
    calib_frames = real_inputs(ckpt, a.calib_frames, demos=slice(4, None), seed=1)
    eval_frames = real_inputs(ckpt, a.eval_frames, demos=slice(0, 4), seed=0)
    calib = {k: np.concatenate([f[k].numpy() for f in calib_frames]) for k in INPUT_NAMES}
    print(f"calibration {len(calib_frames)} frames (demos 5+), evaluation {len(eval_frames)} frames (demos 1-4)")

    # reference: PyTorch FP32 on the GPU
    policy, _, _ = load_policy(ckpt, "cuda")
    net = ACTDeployable(policy).eval()
    gpu_eval = [{k: v.cuda() for k, v in f.items()} for f in eval_frames]
    with torch.inference_mode():
        ref = np.concatenate([net(**f).cpu().numpy() for f in gpu_eval])
        f0 = gpu_eval[0]
        torch_lat = latency_ms(lambda: net(**f0), a.latency_iters)
    del net, policy
    torch.cuda.empty_cache()
    results = {"pytorch_fp32": dict(latency_ms=torch_lat)}
    print(f"PyTorch FP32 reference: {torch_lat['median']:.2f} ms median\n")

    fp32_model = onnx.load(str(fp32_onnx), load_external_data=False)
    groups, keep_fp32 = node_groups(fp32_model), fp32_nodes(fp32_model)
    counts = Counter(groups.values())
    print("layers per group: " + ", ".join(f"{g} {counts[g]}" for g in GROUPS if counts[g]))
    print(f"kept FP32 when not INT8: {len(keep_fp32)} nodes of {FP32_SCOPES}")

    for plan in a.plans:
        d = a.export_dir / plan
        d.mkdir(exist_ok=True)
        variant, engine = d / f"act_{plan}.onnx", d / f"act_{plan}.engine"
        int8_groups = PLANS[plan]
        print(f"\n=== {plan}: INT8 on {int8_groups or 'nothing'}, FP16 elsewhere")

        t0 = time.perf_counter()
        if not int8_groups:
            to_fp16(fp32_onnx, variant, keep_fp32)
            qdq = {}
        else:
            nodes = int8_nodes(fp32_model, int8_groups)
            make_int8(fp32_onnx, variant, nodes, keep_fp32, calib, a.calib_method)
            qdq = qdq_summary(variant, groups)
            print(f"    INT8 layers per group: {qdq}")
        prep_s = time.perf_counter() - t0

        info = build_engine(variant, engine)
        print(f"    engine built in {info['build_s']}s, {info['engine_mb']} MB")

        runner = TRTRunner(engine)
        with torch.inference_mode():
            got = np.concatenate([runner(**f)["actions"].float().cpu().numpy() for f in gpu_eval])
            lat = latency_ms(lambda: runner(**f0), a.latency_iters)
        err = compare(ref, got)
        results[plan] = dict(int8_groups=int8_groups, int8_layers_per_group=qdq, onnx_prep_s=round(prep_s, 1),
                             **info, io_types=runner.io_types(), vs_fp32=err, latency_ms=lat)
        print(f"    vs FP32: executed-action error mean {err['exec_mean_abs']:.4f} (p99 {err['exec_p99_abs']:.4f}), "
              f"max {err['max_abs']:.4f}, gripper flips {err['gripper_flips_exec']}/{err['exec_actions']}")
        print(f"    latency {lat['median']:.2f} ms median, {lat['p99']:.2f} ms p99")
        del runner
        torch.cuda.empty_cache()

    meta = dict(export=str(a.export_dir), checkpoint=str(ckpt), calib_frames=len(calib_frames),
                eval_frames=len(eval_frames), calib_method=a.calib_method, gpu=torch.cuda.get_device_name(0),
                note="errors are in normalised action units; latency is the network only, batch 1, this GPU")
    res_file = a.export_dir / "quantise_results.json"       # keep the results of plans not rebuilt this time
    old = json.loads(res_file.read_text())["results"] if res_file.exists() else {}
    res_file.write_text(json.dumps(dict(meta=meta, results={**old, **results}), indent=2))

    print(f"\n{'plan':14s} {'INT8 groups':28s} {'exec err':>9s} {'p99':>8s} {'flips':>6s} {'median ms':>10s} {'p99 ms':>8s}")
    print(f"{'pytorch_fp32':14s} {'-':28s} {0:9.4f} {0:8.4f} {0:6d} {torch_lat['median']:10.2f} {torch_lat['p99']:8.2f}")
    for plan in a.plans:
        r = results[plan]
        e, lt = r["vs_fp32"], r["latency_ms"]
        print(f"{plan:14s} {','.join(r['int8_groups']) or '-':28s} {e['exec_mean_abs']:9.4f} {e['exec_p99_abs']:8.4f} "
              f"{e['gripper_flips_exec']:6d} {lt['median']:10.2f} {lt['p99']:8.2f}")
    print(f"\nwrote {a.export_dir / 'quantise_results.json'}")


if __name__ == "__main__":
    main()
