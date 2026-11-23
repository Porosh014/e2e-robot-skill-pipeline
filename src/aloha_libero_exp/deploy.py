"""The part of a trained ACT policy that goes into ONNX / TensorRT, and real inputs to test it with.

    ACTDeployable(policy)          the network only: normalised images + state in, normalised actions out
    real_inputs(checkpoint, n)     n real frames from the checkpoint's own demos, normalised like at run time

What is inside the deployable network and what stays outside (see docs/act_quantisation.html):

    outside, before   simulator obs -> 8-d state, flipped images         (sim.to_policy_input)
                      (x - mean) / std with the dataset statistics      (LeRobot preprocessor)
    INSIDE            ResNet18 x2 cameras -> tokens -> encoder x4 -> decoder x1 -> action head
    outside, after    action * std + mean                               (LeRobot postprocessor)
                      queue of 50 actions, execute n_action_steps        (our own loop)

The VAE encoder is not called: at run time ACT feeds a latent of zeros, so the export never contains it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

INPUT_NAMES = ["scene_image", "wrist_image", "state"]
OUTPUT_NAMES = ["actions"]


class ACTDeployable(nn.Module):
    """ACT's network with plain tensors in and out, the form ONNX export needs.

    forward(scene_image (1,3,256,256), wrist_image (1,3,256,256), state (1,8)) -> actions (1,chunk,7)

    All inputs and outputs are NORMALISED (as the LeRobot pre/post-processors produce and expect).
    This calls the exact same ACT forward pass LeRobot uses at inference (policy.predict_action_chunk),
    only with the dict-of-lists input replaced by three tensors.
    """

    def __init__(self, policy):
        super().__init__()
        self.act = policy.model.eval()          # the ACT nn.Module (VAE unused in eval mode)
        self.image_keys = list(policy.config.image_features)  # [scene, wrist] order the model was trained on
        assert len(self.image_keys) == 2, f"expected 2 cameras, got {self.image_keys}"

    def forward(self, scene_image: torch.Tensor, wrist_image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        batch = {"observation.state": state, "observation.images": [scene_image, wrist_image]}
        actions, _ = self.act(batch)
        return actions


def real_inputs(checkpoint: Path, n: int, device: str = "cpu", seed: int = 0,
                demos: slice = slice(0, 4)) -> list[dict[str, torch.Tensor]]:
    """n real frames from the demos this checkpoint was trained on, after the checkpoint's preprocessor.

    demos picks which of the run's demos to sample from (default: the first 4, used for parity checks;
    calibration uses the others, so the two sets never share a demo). Frames are spread over the chosen
    demos so they cover reaching, grasping and placing.
    Returned as dicts with the ONNX input names, each tensor with a batch dimension of 1.
    """
    from aloha_libero_exp.dataset import make_dataset
    from aloha_libero_exp.rollout import load_policy

    run_dir = Path(checkpoint).resolve().parents[2]          # .../<run>/checkpoints/<step>/pretrained_model
    episodes = json.loads((run_dir / "run.json").read_text())["episodes"][demos]
    policy, pre, _ = load_policy(checkpoint, device)
    ds = make_dataset(episodes, policy.config.chunk_size, fps=10)
    keys = list(policy.config.image_features)
    rng = np.random.default_rng(seed)
    frames = []
    for i in sorted(rng.choice(len(ds), size=min(n, len(ds)), replace=False).tolist()):
        s = ds[i]
        b = pre({k: v.unsqueeze(0) for k, v in s.items() if k.startswith("observation.")})
        frames.append({"scene_image": b[keys[0]].float(), "wrist_image": b[keys[1]].float(),
                       "state": b["observation.state"].float()})
    return frames


# ----------------------------------------------------------------------------- block groups
# The ten groups from docs/act_quantisation.html (Part 3). Each ONNX node remembers which PyTorch module
# it came from ("pkg.torch.onnx.name_scopes"), so every Conv / MatMul / Gemm can be put in a group.
GROUPS = {
    "G1": "stem + layer1",
    "G2": "layer2",
    "G3": "layer3",
    "G4": "layer4",
    "G5": "input projections (image 1x1 conv, state Linear)",
    "G6": "encoder attention x4",
    "G7": "encoder FFN x4",
    "G8": "decoder cross-attention",
    "G9": "decoder FFN",
    "G10": "action head",
    "const": "constant at run time (latent projection, decoder self-attention): never quantised",
}

# Which groups are INT8 in each precision plan. Everything not listed runs in FP16.
PLANS = {
    "fp16": [],
    # "expect safe" groups from our discussion; layer2/layer4/decoder FFN still to be tested, head + state kept FP16
    "int8_planned": ["G1", "G3", "G6", "G7", "G8"],
    "int8_all": ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10"],
}


# Modules whose non-INT8 layers stay FP32 instead of FP16 in every plan.
# Decoder cross-attention: TensorRT 11.5's fused FP16 attention kernel gives wrong results for it on this
# GPU (50 queries attending to 130 keys; 90% relative error, while onnxruntime runs the same FP16 graph
# correctly). Kept in FP32, TensorRT cannot use that kernel. Cost: ~2% of the compute.
FP32_SCOPES = ["act.decoder.layers.0.multihead_attn"]


def _scopes(node) -> list[str]:
    import ast

    md = {p.key: p.value for p in node.metadata_props}
    return ast.literal_eval(md.get("pkg.torch.onnx.name_scopes", "[]"))


def fp32_nodes(model) -> list[str]:
    """Names of all nodes (any op type) belonging to FP32_SCOPES. Use on the exported FP32 model,
    which still has the module metadata; node names are unchanged by later conversions."""
    return [n.name for n in model.graph.node if any(s in _scopes(n) for s in FP32_SCOPES)]


def _group_of(scopes: list[str]) -> str | None:
    s = " ".join(scopes)
    rules = [
        ("act.backbone.conv1", "G1"), ("act.backbone.layer1", "G1"), ("act.backbone.layer2", "G2"),
        ("act.backbone.layer3", "G3"), ("act.backbone.layer4", "G4"),
        ("act.encoder_img_feat_input_proj", "G5"), ("act.encoder_robot_state_input_proj", "G5"),
        ("act.encoder_latent_input_proj", "const"),
        ("act.decoder.layers.0.self_attn", "const"), ("act.decoder.layers.0.multihead_attn", "G8"),
        ("act.decoder.layers.0.linear", "G9"), ("act.action_head", "G10"),
    ]
    for prefix, g in rules:
        if prefix in s:
            return g
    if "act.encoder.layers." in s:
        return "G6" if ".self_attn" in s else "G7" if ".linear" in s else None
    return None


def node_groups(model) -> dict[str, str]:
    """{onnx node name: group} for every Conv / MatMul / Gemm node (the layers INT8 can apply to)."""
    out = {}
    for node in model.graph.node:
        if node.op_type not in ("Conv", "MatMul", "Gemm"):
            continue
        g = _group_of(_scopes(node))
        if g is None:
            raise ValueError(f"cannot place node {node.name} in a group: {_scopes(node)}")
        out[node.name] = g
    return out
