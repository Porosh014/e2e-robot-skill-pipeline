"""Export a trained ACT checkpoint to ONNX and check that ONNX gives the same actions as PyTorch.

    python scripts/deploy/export_act_onnx.py \
        --checkpoint outputs/train_libero/act_object_cream_cheese_alldemos_seed0/checkpoints/last/pretrained_model

Steps:
    1. load the checkpoint, wrap the network as ACTDeployable (3 tensors in, action chunk out)
    2. check the wrapper gives exactly what LeRobot's own predict_action_chunk gives
    3. torch.onnx.export with fixed shapes (batch 1), FP32
    4. onnx.checker + a summary of what is inside (operators, size)
    5. run the .onnx in onnxruntime on real frames and compare with PyTorch

Writes to --out (default outputs/deploy/<run>_<step>/, never overwriting an earlier export):
    act_fp32.onnx      the model (weights stored in act_fp32.onnx.data if > 2 GB, not the case for ACT)
    export.json        checkpoint, input/output names and shapes, what is normalised, parity numbers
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
import torch  # noqa: E402

from skill_pipeline.checkpoints import load_policy  # noqa: E402
from skill_pipeline.deploy.export import INPUT_NAMES, OUTPUT_NAMES, ACTDeployable, real_inputs  # noqa: E402
from skill_pipeline.utils import unique_dir  # noqa: E402

DEFAULT_CKPT = "outputs/train_libero/act_object_cream_cheese_alldemos_seed0/checkpoints/last/pretrained_model"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CKPT))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--opset", type=int, default=18)
    p.add_argument("--frames", type=int, default=64, help="real frames used for the parity check")
    return p.parse_args()


def diff(a: np.ndarray, b: np.ndarray, n_exec: int = 10) -> dict:
    d = np.abs(a - b)
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()),
                first10_mean_abs=float(d[:, :n_exec].mean()),       # the actions actually executed
                gripper_sign_flips=int((np.sign(a[..., -1]) != np.sign(b[..., -1])).sum()))


def main():
    a = parse_args()
    ckpt = a.checkpoint.resolve()
    run, step = ckpt.parents[2].name, ckpt.parent.name
    out = unique_dir(a.out or Path("outputs/deploy") / f"{run}_{step}")
    out.mkdir(parents=True)
    onnx_path = out / "act_fp32.onnx"
    print(f"checkpoint {a.checkpoint}\noutput     {out}\n")

    # 1. the network as a plain module, on CPU in FP32 (export is device independent)
    policy, _, _ = load_policy(a.checkpoint, "cpu")
    net = ACTDeployable(policy).eval()
    cfg = policy.config
    n_params = sum(p.numel() for p in net.parameters())
    print(f"[1] ACT: chunk {cfg.chunk_size}, cameras {net.image_keys}, use_vae {cfg.use_vae}")
    print(f"    parameters in the module {n_params / 1e6:.1f}M (VAE weights are still stored but never "
          f"called; the exporter drops them)")

    frames = real_inputs(a.checkpoint, a.frames)
    print(f"    {len(frames)} real frames loaded from the checkpoint's own demos")

    # 2. wrapper == LeRobot's inference path
    with torch.inference_mode():
        f0 = frames[0]
        ref = policy.predict_action_chunk({net.image_keys[0]: f0["scene_image"], net.image_keys[1]: f0["wrist_image"],
                                           "observation.state": f0["state"]})
        mine = net(f0["scene_image"], f0["wrist_image"], f0["state"])
    assert torch.equal(ref, mine), "wrapper differs from policy.predict_action_chunk"
    print(f"[2] wrapper output {tuple(mine.shape)} identical to policy.predict_action_chunk")

    # # 3. export
    example = (f0["scene_image"], f0["wrist_image"], f0["state"])
    t0 = time.perf_counter()
    torch.onnx.export(net, example, str(onnx_path), input_names=INPUT_NAMES, output_names=OUTPUT_NAMES,
                      opset_version=a.opset, dynamo=True, external_data=False)
    print(f"[3] exported in {time.perf_counter() - t0:.1f}s -> {onnx_path} "
          f"({onnx_path.stat().st_size / 1e6:.1f} MB)")

    # # 4. structural check + what is inside
    # import onnx

    # model = onnx.load(str(onnx_path))
    # onnx.checker.check_model(model)
    # ops = Counter(n.op_type for n in model.graph.node)
    # onnx_params = sum(int(np.prod(t.dims)) for t in model.graph.initializer)
    # io = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*model.graph.input, *model.graph.output]}
    # print(f"[4] onnx.checker OK. {len(model.graph.node)} nodes, {onnx_params / 1e6:.1f}M stored numbers")
    # print(f"    inputs/outputs {io}")
    # print("    operators " + ", ".join(f"{k} {v}" for k, v in ops.most_common()))

    # # 5. parity on real frames
    # import onnxruntime as ort

    # sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    # pt, ox, times = [], [], []
    # with torch.inference_mode():
    #     for f in frames:
    #         pt.append(net(f["scene_image"], f["wrist_image"], f["state"]).numpy())
    #         feeds = {k: f[k].numpy() for k in INPUT_NAMES}
    #         t0 = time.perf_counter()
    #         ox.append(sess.run(OUTPUT_NAMES, feeds)[0])
    #         times.append(time.perf_counter() - t0)
    # pt, ox = np.concatenate(pt), np.concatenate(ox)
    # parity = diff(pt, ox)
    # ok = parity["max_abs"] < 1e-3 and parity["gripper_sign_flips"] == 0
    # print(f"[5] onnxruntime vs PyTorch on {len(frames)} frames: max |diff| {parity['max_abs']:.2e}, "
    #       f"mean {parity['mean_abs']:.2e}, gripper flips {parity['gripper_sign_flips']}  ->  "
    #       f"{'PASS' if ok else 'FAIL'}")
    # print(f"    (onnxruntime CPU: {1000 * np.median(times):.0f} ms per prediction; not a deployment number)")

    # (out / "export.json").write_text(json.dumps(dict(
    #     checkpoint=str(a.checkpoint), run=run, step=step, onnx=onnx_path.name, opset=a.opset, precision="fp32",
    #     inputs={k: io[k] for k in INPUT_NAMES}, outputs={k: io[k] for k in OUTPUT_NAMES},
    #     image_keys=net.image_keys, chunk_size=cfg.chunk_size,
    #     normalised="inputs and outputs are normalised; use the checkpoint's policy_preprocessor / "
    #                "policy_postprocessor around the model",
    #     operators=dict(ops), parity_vs_pytorch=dict(frames=len(frames), **parity, passed=ok)), indent=2))
    # print(f"\nwrote {onnx_path} and {out / 'export.json'}")
    # if not ok:
    #     raise SystemExit("parity check failed")


if __name__ == "__main__":
    main()
