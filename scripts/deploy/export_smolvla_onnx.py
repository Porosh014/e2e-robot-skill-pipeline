"""Export a trained SmolVLA checkpoint to ONNX (two networks) and check that ONNX gives the same actions as PyTorch.

    python scripts/deploy/export_smolvla_onnx.py \
        --checkpoint outputs/train_libero/smolvla_8tasks_alldemos_chunk50_seed0_run5/checkpoints/060000/pretrained_model

SmolVLA is exported as two networks, because one prediction is a loop (see skill_pipeline.deploy.smolvla_export):
    prefix.onnx    2 images + instruction + state -> key/value cache of the 16 VLM layers   (run once)
    expert.onnx    noisy chunk + time + cache -> velocity                                   (run 10 times)

Steps:
    1. load the checkpoint, pin the vision encoder's patch positions to the trained ones, convert to FP32
       (the checkpoint runs in bfloat16; ONNX is exported in FP32 and every lower precision is made from it)
    2. check the split networks + Python loop give exactly what SmolVLA's own sample_actions gives
    3. torch.onnx.export both networks, FP32, fixed shapes (batch 1)
    4. onnx.checker + a summary of what is inside
    5. run both .onnx files in onnxruntime on real frames (full 10-step prediction) and compare with PyTorch

Writes to --out (default outputs/deploy/<run>_<step>/, never overwriting an earlier export):
    prefix.onnx (+ prefix.onnx.data), expert.onnx (+ expert.onnx.data)   weights stored next to the graph
    export.json   checkpoint, input/output names and shapes, position ids, parity numbers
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
from skill_pipeline.deploy.smolvla_export import (  # noqa: E402
    EXPERT_INPUTS, EXPERT_OUTPUTS, PREFIX_INPUTS, PREFIX_OUTPUTS, SmolVLAExpertStep, SmolVLAPrefix, as_named,
    pin_vision_position_ids, real_inputs, sample_actions)
from skill_pipeline.utils import unique_dir  # noqa: E402

DEFAULT_CKPT = "outputs/train_libero/smolvla_8tasks_alldemos_chunk50_seed0_run5/checkpoints/060000/pretrained_model"
N_EXEC = 10     # actions executed per prediction (n_action_steps)
N_ACTION = 7    # real action numbers; the network pads to 32


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CKPT))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--opset", type=int, default=18)
    p.add_argument("--frames", type=int, default=16, help="real frames used for the parity check")
    p.add_argument("--device", default="cuda", help="where PyTorch and onnxruntime run the parity check")
    return p.parse_args()


def action_diff(ref: torch.Tensor, got: torch.Tensor) -> dict:
    """How far two sets of action chunks (frames, chunk, 7) are apart, in normalised action units."""
    d = (ref - got).abs()
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()),
                exec_mean_abs=float(d[:, :N_EXEC].mean()),          # the actions actually executed
                gripper_sign_flips=int((torch.sign(ref[:, :N_EXEC, -1]) != torch.sign(got[:, :N_EXEC, -1])).sum()))


def onnx_summary(path: Path) -> dict:
    """Structural check of one exported file, plus its operators, size and input/output shapes."""
    onnx.checker.check_model(str(path))                     # by path: the weights are in a separate .data file
    model = onnx.load(str(path), load_external_data=False)
    io = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*model.graph.input, *model.graph.output]}
    return dict(nodes=len(model.graph.node), operators=dict(Counter(n.op_type for n in model.graph.node).most_common()),
                io_shapes=io, size_mb=round((path.stat().st_size + path.with_suffix(".onnx.data").stat().st_size) / 1e6, 1))


def onnxruntime_network(path: Path, output_names: list[str], device: str):
    """An onnxruntime session callable like the PyTorch wrappers: keyword tensors in, {name: tensor} out."""
    import onnxruntime as ort

    provider = "CUDAExecutionProvider" if device.startswith("cuda") else "CPUExecutionProvider"
    session = ort.InferenceSession(str(path), providers=[provider])
    input_names = [i.name for i in session.get_inputs()]

    def call(**feeds):
        results = session.run(output_names, {n: feeds[n].cpu().numpy() for n in input_names})
        return {n: torch.from_numpy(r).to(device) for n, r in zip(output_names, results)}
    return call


def predict_all(prefix, expert_step, frames, noises, num_steps: int) -> torch.Tensor:
    """Action chunks (frames, chunk, 7) for every frame, each from its own fixed starting noise."""
    chunks = [sample_actions(prefix, expert_step, f, n.clone(), num_steps)[0, :, :N_ACTION] for f, n in zip(frames, noises)]
    return torch.stack(chunks).float().cpu()


def main():
    a = parse_args()
    ckpt = a.checkpoint.resolve()
    run, step = ckpt.parents[2].name, ckpt.parent.name
    out = unique_dir(a.out or Path("outputs/deploy") / f"{run}_{step}")
    out.mkdir(parents=True)
    print(f"checkpoint {a.checkpoint}\noutput     {out}\n")

    # 1. the network in FP32, with the patch positions it was trained with
    policy, _, _ = load_policy(a.checkpoint, a.device)
    model, cfg = policy.model, policy.config
    trained_dtype = model.vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding.weight.dtype
    position_ids = pin_vision_position_ids(model, trained_dtype)
    model.float().eval()
    print(f"[1] SmolVLA: chunk {cfg.chunk_size}, {cfg.num_steps} flow-matching steps, cameras {list(cfg.image_features)}")
    print(f"    checkpoint runs in {trained_dtype}; patch positions pinned to the {trained_dtype} ones "
          f"(rows {(position_ids[::32][:4] // 32).tolist()}...), model converted to FP32 for export")

    frames = [{k: v.to(a.device) for k, v in f.items()} for f in real_inputs(a.checkpoint, a.frames)]
    generator = torch.Generator(device=a.device).manual_seed(0)
    noises = [torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device=a.device, generator=generator) for _ in frames]
    print(f"    {len(frames)} real frames from the checkpoint's own demos (all 8 tasks)")

    # 2. split networks + loop == SmolVLA's own sample_actions
    prefix_net, expert_net = SmolVLAPrefix(model).eval(), SmolVLAExpertStep(model).eval()
    prefix_fn = as_named(prefix_net, PREFIX_INPUTS, PREFIX_OUTPUTS)
    expert_fn = as_named(expert_net, EXPERT_INPUTS, EXPERT_OUTPUTS)
    f0 = frames[0]
    with torch.inference_mode():
        own = model.sample_actions([f0["image_0"], f0["image_1"]], [torch.ones(1, dtype=torch.bool, device=a.device)] * 2,
                                   f0["lang_tokens"], f0["lang_mask"], f0["state"], noise=noises[0].clone())
        split = sample_actions(prefix_fn, expert_fn, f0, noises[0].clone(), cfg.num_steps)
    assert torch.equal(own, split), "split networks differ from SmolVLA's sample_actions"
    print(f"[2] split networks + loop: output {tuple(split.shape)} identical to model.sample_actions")

    # 3. export (on CPU: export does not depend on the device, and the GPU memory stays free)
    model.cpu()
    cpu = lambda f: {k: v.cpu() for k, v in f.items()}                       # noqa: E731
    with torch.inference_mode():
        example_cache = prefix_net(*[cpu(f0)[n] for n in PREFIX_INPUTS])
    example_prefix = tuple(cpu(f0)[n] for n in PREFIX_INPUTS)
    example_expert = (noises[0].cpu(), torch.tensor([1.0]), *example_cache)
    for name, net, example, inputs, outputs in (("prefix", prefix_net, example_prefix, PREFIX_INPUTS, PREFIX_OUTPUTS),
                                                ("expert", expert_net, example_expert, EXPERT_INPUTS, EXPERT_OUTPUTS)):
        t0 = time.perf_counter()
        torch.onnx.export(net, example, str(out / f"{name}.onnx"), input_names=inputs, output_names=outputs,
                          opset_version=a.opset, dynamo=True, external_data=True)
        print(f"[3] {name} exported in {time.perf_counter() - t0:.0f}s")
    model.to(a.device)

    # 4. structural check
    summaries = {name: onnx_summary(out / f"{name}.onnx") for name in ("prefix", "expert")}
    for name, s in summaries.items():
        top = ", ".join(f"{k} {v}" for k, v in list(s["operators"].items())[:6])
        print(f"[4] {name}.onnx: onnx.checker OK, {s['nodes']} nodes, {s['size_mb']} MB; {top}, ...")

    # 5. parity: full predictions, PyTorch FP32 vs onnxruntime FP32, same starting noise
    with torch.inference_mode():
        reference = predict_all(prefix_fn, expert_fn, frames, noises, cfg.num_steps)
    t0 = time.perf_counter()
    ort_actions = predict_all(onnxruntime_network(out / "prefix.onnx", PREFIX_OUTPUTS, a.device),
                              onnxruntime_network(out / "expert.onnx", EXPERT_OUTPUTS, a.device),
                              frames, noises, cfg.num_steps)
    ort_s = (time.perf_counter() - t0) / len(frames)
    parity = action_diff(reference, ort_actions)
    ok = parity["exec_mean_abs"] < 1e-2 and parity["gripper_sign_flips"] == 0
    print(f"[5] onnxruntime vs PyTorch, {len(frames)} full predictions: executed-action error "
          f"{parity['exec_mean_abs']:.2e}, max {parity['max_abs']:.2e}, gripper flips {parity['gripper_sign_flips']}"
          f"  ->  {'PASS' if ok else 'FAIL'}")
    print(f"    (onnxruntime {a.device}: {1000 * ort_s:.0f} ms per prediction; not a deployment number)")

    (out / "export.json").write_text(json.dumps(dict(
        policy="smolvla", checkpoint=str(a.checkpoint), run=run, step=step, opset=a.opset, precision="fp32",
        networks={"prefix": "prefix.onnx", "expert": "expert.onnx"},
        inputs={"prefix": PREFIX_INPUTS, "expert": EXPERT_INPUTS}, outputs={"prefix": PREFIX_OUTPUTS, "expert": EXPERT_OUTPUTS},
        chunk_size=cfg.chunk_size, num_steps=cfg.num_steps, max_action_dim=cfg.max_action_dim, trained_dtype=str(trained_dtype),
        position_ids=f"vision patch positions pinned to the {trained_dtype} ones (see smolvla_export.trained_position_ids)",
        normalised="state and actions are normalised, images prepared by policy.prepare_images; use the "
                   "checkpoint's processors and the policy's prepare_* around the networks",
        onnx=summaries, parity_vs_pytorch_fp32=dict(frames=len(frames), **parity, passed=ok)), indent=2))
    print(f"\nwrote {out}")
    if not ok:
        raise SystemExit("parity check failed")


if __name__ == "__main__":
    main()
