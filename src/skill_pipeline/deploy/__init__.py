"""Stage 4, deployment: from a trained policy to a TensorRT engine that is checked against the original.

One file per policy, everything else shared by both:

    act.py            ACT: the network as plain tensors for ONNX, test inputs, layer groups, precision plans
    smolvla.py        SmolVLA: prefix + expert networks, the 10-step loop, position-id fix, precision plans

    onnx_variants.py  FP16 conversion of an exported model; which PyTorch module an ONNX node came from
    trt_engine.py     build a TensorRT engine, run it, plug it into a LeRobot policy
    validation.py     action error and latency of a deployed network against the original
    profiling.py      where the time goes inside a PyTorch policy (section timer, weight summary)
"""
