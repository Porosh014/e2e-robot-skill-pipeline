"""Stage 2, training.

    config.py    read and check the JSON run config; build LeRobot's ACTConfig or SmolVLAConfig from it
    loop.py      the training loop shared by every policy (train, log, save checkpoints)
    act.py       ACT: data, model from scratch, optimizer
    smolvla.py   SmolVLA: data, pretrained model, optimizer and learning-rate schedule

A new policy type adds a builder module like act.py / smolvla.py and its keys in config.POLICY_KEYS.
"""
