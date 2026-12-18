"""Which parts of the exported SmolVLA networks run in which precision: plans and FP32 exceptions.

    PLANS                     precision of each network (prefix, expert) in each plan
    FP32_SCOPES               modules kept in FP32 in every plan, per network (FP16 overflow, see below)
    fp32_nodes(model, net)    names of the ONNX nodes that must stay FP32

Each ONNX node remembers which PyTorch module it came from ("pkg.torch.onnx.name_scopes" metadata, written
by the exporter), so a module path can be turned into node names.
"""

from __future__ import annotations

import ast
import re

# Precision of each of the two networks in each plan. INT8 plans will be added here.
PLANS = {
    "fp16": {"prefix": "fp16", "expert": "fp16"},
}

# Modules kept in FP32 in every plan, as regular expressions on module paths.
#
# prefix, RMSNorm of the 16 VLM language layers: embed_prefix multiplies the image embeddings by
#   sqrt(960) ~ 31, so image tokens enter the language layers with values up to ~3,000. RMSNorm averages
#   x^2: up to ~100,000, above FP16's maximum of 65,504. In FP16 that is infinity, the norm outputs zeros
#   and every image token is lost (100% error on the image part of the key/value cache, in TensorRT and
#   in onnxruntime alike). In FP32 the error drops to 0.7%. bfloat16 has FP32's range, so the trained
#   model never hit this. The values themselves (~3,000) fit in FP16; only the squares do not.
#   Cost: 217 small nodes of ~2,150, almost no compute.
# expert: its values stay below ~10, nothing to keep in FP32.
FP32_SCOPES = {
    "prefix": [r"text_model\.(layers\.\d+\.(input_layernorm|post_attention_layernorm)|norm)$"],
    "expert": [],
}


def node_scopes(node) -> list[str]:
    """The PyTorch module paths an ONNX node was exported from (outermost first)."""
    metadata = {p.key: p.value for p in node.metadata_props}
    return ast.literal_eval(metadata.get("pkg.torch.onnx.name_scopes", "[]"))


def fp32_nodes(model, network: str) -> list[str]:
    """Names of all nodes of `model` (the exported FP32 ONNX of `network`) inside FP32_SCOPES[network]."""
    patterns = [re.compile(p) for p in FP32_SCOPES[network]]
    names = []
    for node in model.graph.node:
        if any(p.search(scope) for p in patterns for scope in node_scopes(node)):
            names.append(node.name)
    return names
