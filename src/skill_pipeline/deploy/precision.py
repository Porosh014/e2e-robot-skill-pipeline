"""Which layers of the exported ACT run in INT8, FP16 or FP32: layer groups and precision plans.

    GROUPS                 the ten layer groups G1..G10 (see docs/act_quantisation.html, Part 3)
    PLANS                  which groups are INT8 in each plan; everything else runs in FP16
    FP32_SCOPES            modules kept in FP32 in every plan (a TensorRT kernel bug, see below)
    node_groups(model)     {ONNX node name: group} for every Conv / MatMul / Gemm node
    int8_nodes(model, gs)  the nodes a plan quantises: weight layers of those groups, no attention products
    fp32_nodes(model)      names of the nodes that must stay FP32

Each ONNX node remembers which PyTorch module it came from ("pkg.torch.onnx.name_scopes"), so every
Conv / MatMul / Gemm can be put in a group.
"""

from __future__ import annotations

import ast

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


def _scopes(node) -> list[str]:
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


def is_attention_product(node) -> bool:
    """Q @ K^T and softmax @ V inside an attention block: MatMuls of two activations, no weights.
    ACT's nn.MultiheadAttention computes them with torch.bmm, so their module scope ends in 'bmm'."""
    scopes = _scopes(node)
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
        g = _group_of(_scopes(node))
        if g is None:
            raise ValueError(f"cannot place node {node.name} in a group: {_scopes(node)}")
        out[node.name] = g
    return out
