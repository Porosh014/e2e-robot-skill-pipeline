"""Stage 3, closed-loop evaluation in the LIBERO simulator.

    sim.py       build a task's scene, vary it (layouts, object shifts), observation -> policy input
    rollout.py   run one episode with statistics and a failure stage
    metrics.py   success-rate confidence intervals, paired McNemar test

Domain randomisation (lighting, textures, camera, physics) will live here as randomization.py.
"""
