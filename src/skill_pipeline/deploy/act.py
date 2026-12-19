"""Everything ACT-specific about deployment: the network that goes into ONNX / TensorRT, and its precision.

Export
    ACTDeployable(policy)          the network only: normalised images + state in, normalised actions out
    real_inputs(checkpoint, n)     n real frames from the checkpoint's own demos, normalised like at run time

Precision (which layers run in INT8, FP16 or FP32)
    GROUPS                 the ten layer groups G1..G10 (see docs/act_quantisation.html, Part 3)
    PLANS                  which groups are INT8 in each plan; everything else runs in FP16
    FP32_SCOPES            modules kept in FP32 in every plan (a TensorRT kernel bug, see below)
    node_groups(model)     {ONNX node name: group} for every Conv / MatMul / Gemm node
    int8_nodes(model, gs)  the nodes a plan quantises: weight layers of those groups, no attention products
    fp32_nodes(model)      names of the nodes that must stay FP32

What is inside the deployable network and what stays outside (see docs/act_quantisation.html):

    outside, before   simulator obs -> 8-d state, flipped images         (evaluation.sim.to_policy_input)
                      (x - mean) / std with the dataset statistics      (LeRobot preprocessor)
    INSIDE            ResNet18 x2 cameras -> tokens -> encoder x4 -> decoder x1 -> action head
    outside, after    action * std + mean                               (LeRobot postprocessor)
                      queue of 50 actions, execute n_action_steps        (our own loop)

The VAE encoder is not called: at run time ACT feeds a latent of zeros, so the export never contains it.
Each ONNX node remembers which PyTorch module it came from, so every layer can be put in a group.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from skill_pipeline.deploy.onnx_variants import node_scopes

# ============================================================================ export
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
    from skill_pipeline.checkpoints import load_policy, run_demos
    from skill_pipeline.data.torch_dataset import sample_frames

    episodes = run_demos(checkpoint)[demos]
    policy, preprocessor, _ = load_policy(checkpoint, device)
    scene_key, wrist_key = list(policy.config.image_features)

    frames = []
    for raw in sample_frames(episodes, policy.config.chunk_size, n, seed):
        raw.pop("task")                                      # ACT has no instruction input
        batch = preprocessor(raw)
        frames.append({"scene_image": batch[scene_key].float(),
                       "wrist_image": batch[wrist_key].float(),
                       "state": batch["observation.state"].float()})
    return frames


# ============================================================================ precision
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
    # Only the weight layers of a group become INT8, never its attention products (see int8_nodes).
    "int8_planned": ["G1", "G3", "G6", "G7", "G8"],
    "int8_all": ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10"],
}


# Modules whose non-INT8 layers stay FP32 instead of FP16 in every plan.
# Decoder cross-attention: TensorRT 11.5's fused FP16 attention kernel gives wrong results for it on this
# GPU (50 queries attending to 130 keys; 90% relative error, while onnxruntime runs the same FP16 graph
# correctly). Kept in FP32, TensorRT cannot use that kernel. Cost: ~2% of the compute.
FP32_SCOPES = ["act.decoder.layers.0.multihead_attn"]


def fp32_nodes(model) -> list[str]:
    """Names of all nodes (any op type) belonging to FP32_SCOPES. Use on the exported FP32 model,
    which still has the module metadata; node names are unchanged by later conversions."""
    return [n.name for n in model.graph.node if any(s in node_scopes(n) for s in FP32_SCOPES)]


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


def is_attention_product(node) -> bool:
    """Q @ K^T and softmax @ V inside an attention block: MatMuls of two activations, no weights.
    ACT's nn.MultiheadAttention computes them with torch.bmm, so their module scope ends in 'bmm'."""
    scopes = node_scopes(node)
    return node.op_type == "MatMul" and bool(scopes) and scopes[-1].split("_")[0] == "bmm"


def int8_nodes(model, int8_groups: list[str]) -> list[str]:
    """The nodes a plan quantises: every weight layer (Conv / MatMul / Gemm) of the plan's groups.

    Attention products are left out. With Q/DQ on them and on the Q/K/V projections, TensorRT 11.5 fuses
    the whole attention into one INT8 kernel that gives wrong results on this GPU (encoder attention 0.29,
    decoder cross-attention 0.70 mean action error, while onnxruntime runs the same INT8 file at ~0.02).
    Quantising only the weight layers gives 0.003 for the same blocks. They stay FP16 (FP32 inside G8)."""
    groups = node_groups(model)
    products = {n.name for n in model.graph.node if is_attention_product(n)}
    return [n for n, g in groups.items() if g in int8_groups and n not in products]


def node_groups(model) -> dict[str, str]:
    """{onnx node name: group} for every Conv / MatMul / Gemm node (the layers INT8 can apply to)."""
    out = {}
    for node in model.graph.node:
        if node.op_type not in ("Conv", "MatMul", "Gemm"):
            continue
        g = _group_of(node_scopes(node))
        if g is None:
            raise ValueError(f"cannot place node {node.name} in a group: {node_scopes(node)}")
        out[node.name] = g
    return out
