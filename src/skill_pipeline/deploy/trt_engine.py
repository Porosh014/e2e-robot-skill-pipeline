"""TensorRT: build an engine from ONNX, run it on torch tensors, and plug it into a LeRobot ACT policy.

    build_engine(onnx, engine)     ONNX -> serialized TensorRT engine (.engine)
    TRTRunner(engine)              run it: torch CUDA tensors in, torch CUDA tensors out
    use_engine(policy, engine)     swap ACT's PyTorch network for the engine, keep everything else

TensorRT 11 builds "strongly typed" networks only: there is no FP16 / INT8 switch at build time. The
precision of every layer is written in the ONNX file itself (FP16 types, or INT8 Q/DQ markers), so the
precision plan is decided when the ONNX variants are made, and the build step is the same for all.

An engine is tied to the GPU and TensorRT version that built it. Build again on the Jetson from the
same ONNX file; never copy .engine files between machines.
"""

from __future__ import annotations

import time
from pathlib import Path

import tensorrt as trt
import torch
from torch import nn

_LOGGER = trt.Logger(trt.Logger.WARNING)
_DTYPES = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int8: torch.int8, trt.int32: torch.int32,
           trt.int64: torch.int64, trt.bool: torch.bool}


def build_engine(onnx_path: Path, engine_path: Path, workspace_gb: float = 4.0) -> dict:
    """Parse the ONNX file and build an engine. Returns build info (time, size)."""
    builder = trt.Builder(_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, _LOGGER)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse {onnx_path}:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build an engine from {onnx_path}")
    Path(engine_path).write_bytes(bytes(plan))
    return dict(build_s=round(time.perf_counter() - t0, 1), engine_mb=round(Path(engine_path).stat().st_size / 1e6, 1))


class TRTRunner:
    """One engine, batch size 1, fixed shapes. Inputs are cast to whatever type the engine expects."""

    def __init__(self, engine_path: Path, device: str = "cuda"):
        self.device = torch.device(device)
        self.engine = trt.Runtime(_LOGGER).deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs = [], {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = _DTYPES[self.engine.get_tensor_dtype(name)]
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append((name, dtype))
            else:
                shape = tuple(self.engine.get_tensor_shape(name))
                self.outputs[name] = torch.empty(shape, dtype=dtype, device=self.device)
                self.context.set_tensor_address(name, self.outputs[name].data_ptr())
        self._keep = {}

    def io_types(self) -> dict:
        return {**{n: str(d) for n, d in self.inputs}, **{n: str(t.dtype) for n, t in self.outputs.items()}}

    def __call__(self, **feeds: torch.Tensor) -> dict[str, torch.Tensor]:
        stream = torch.cuda.current_stream(self.device)
        for name, dtype in self.inputs:
            t = feeds[name].to(self.device, dtype).contiguous()
            self._keep[name] = t                      # keep alive until the engine has read it
            self.context.set_tensor_address(name, t.data_ptr())
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return self.outputs                           # reused buffers: copy if you keep them


class TRTActNetwork(nn.Module):
    """Stands in for LeRobot's ACT nn.Module: same call (batch dict) and same return (actions, (None, None))."""

    def __init__(self, engine_path: Path, device: str = "cuda"):
        super().__init__()
        self.runner = TRTRunner(engine_path, device)

    def forward(self, batch: dict) -> tuple[torch.Tensor, tuple[None, None]]:
        scene, wrist = batch["observation.images"]
        out = self.runner(scene_image=scene, wrist_image=wrist, state=batch["observation.state"])
        return out["actions"].float().clone(), (None, None)


def use_engine(policy, engine_path: Path, device: str = "cuda"):
    """Replace the policy's PyTorch network by the TensorRT engine.

    Everything around the network stays LeRobot's own code: the action queue (n_action_steps), temporal
    ensembling, and the pre/post-processors. So a PyTorch run and a TensorRT run differ ONLY in the network.
    """
    policy.model = TRTActNetwork(engine_path, device)
    torch.cuda.empty_cache()
    return policy
