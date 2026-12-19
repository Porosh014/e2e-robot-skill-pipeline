"""e2e-robot-skill-pipeline: from human demonstrations to a validated, deployable robot skill.

Four stages, one subpackage each, used in this order:

    data/         demonstrations -> training data: read lerobot/libero, choose demos, build datasets
    train/        training: the JSON run config, the shared loop, ACT and SmolVLA set-up
    evaluation/   closed-loop evaluation in the LIBERO simulator: rollouts, failure stages, metrics
    deploy/       deployment: ONNX export, precision plans, TensorRT engines, validation, profiling

Shared by several stages:

    tasks.py        the experiment's tasks, with dataset ids and simulator ids
    checkpoints.py  save and load trained policies; a checkpoint's run folder and demos
    config_io.py    strict reading of the JSON config files
    utils.py        small helpers

Import rules: train never imports evaluation or deploy (training needs no simulator and no TensorRT);
only evaluation imports LIBERO / robosuite, only deploy imports TensorRT. Package __init__ files import
nothing, so importing one stage never loads another stage's heavy dependencies.
"""
