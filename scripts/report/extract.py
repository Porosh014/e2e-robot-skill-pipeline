"""Training curves of every ACT run -> curves.json (input for build.py)."""
import json, sys
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
out = {}
for run in sorted(Path("outputs/train_libero").glob("act_*")):
    if not (run / "tensorboard").exists():
        continue
    ea = EventAccumulator(str(run / "tensorboard"), size_guidance={"scalars": 0}); ea.Reload()
    out[run.name] = {t: [[e.step, round(e.value, 6)] for e in ea.Scalars(t)] for t in ea.Tags()["scalars"]}
    print(run.name, {t: v[-1] for t, v in out[run.name].items() if t in ("train/l1", "train/kl")})
json.dump(out, open(sys.argv[1], "w"))
