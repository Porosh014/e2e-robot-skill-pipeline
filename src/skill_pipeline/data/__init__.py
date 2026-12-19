"""Stage 1, demonstrations -> training data.

    libero.py         LiberoData: the lerobot/libero dataset as tables and per-episode arrays
    torch_dataset.py  the torch Dataset and DataLoader a training run reads; real frames to test exports
    __main__.py       python -m skill_pipeline.data: tasks + data together, down to one training sample
"""
