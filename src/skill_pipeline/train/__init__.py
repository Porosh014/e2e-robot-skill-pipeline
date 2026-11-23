"""Stage 2, training.

    config.py   read and check the JSON run config; build LeRobot's ACTConfig from it
    act.py      the ACT training loop (build data, model, optimizer; train; save checkpoints)

A new policy type (e.g. SmolVLA) adds its own config section and loop module next to these.
"""
