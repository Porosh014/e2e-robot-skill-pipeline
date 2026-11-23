"""Stage 4, deployment.

    export.py      ACTDeployable (network with plain tensors in and out) and real test inputs
    precision.py   layer groups and INT8 / FP16 / FP32 precision plans
    trt_engine.py  build a TensorRT engine, run it, plug it into a LeRobot policy
"""
