"""ONNX helpers shared by the ACT and SmolVLA deployment: reading where a node came from, and the FP16 variant.

    node_scopes(node)                      the PyTorch module paths an exported node belongs to
    to_fp16(src, out, keep_fp32, ...)      the FP32 export with every float tensor in FP16, except keep_fp32
"""

from __future__ import annotations

import ast
from pathlib import Path

import onnx


def node_scopes(node) -> list[str]:
    """The PyTorch module paths an ONNX node was exported from, outermost first,
    e.g. ["act", "act.decoder", "act.decoder.layers.0.multihead_attn"].

    The dynamo exporter stores them in the node's metadata. Only the exported FP32 model has them:
    run this on that model; later conversions keep the node names, so the names can be used there.
    """
    metadata = {p.key: p.value for p in node.metadata_props}
    return ast.literal_eval(metadata.get("pkg.torch.onnx.name_scopes", "[]"))


def to_fp16(src: Path, out: Path, keep_fp32: list[str], external_data: bool = False) -> None:
    """Write `src` with all float tensors in FP16, except the nodes named in keep_fp32.

    Inputs and outputs stay FP32, so the caller feeds and reads FP32 whatever the inside runs in.
    external_data: store the weights in a separate <out>.data file (needed above ONNX's 2 GB limit).
    """
    from modelopt.onnx.autocast import convert_to_f16

    exclude = [f"^{name}$" for name in keep_fp32] or None    # exact names (modelopt uses re.match)
    model = convert_to_f16(onnx.load(str(src)), keep_io_types=True, nodes_to_exclude=exclude)

    if external_data:
        onnx.save(model, str(out), save_as_external_data=True, location=out.name + ".data")
    else:
        onnx.save(model, str(out))
