"""Training curves of every ACT and SmolVLA run -> curves.json (input for build.py)."""
import json, sys
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
out = {}
runs = sorted(Path("outputs/train_libero").glob("act_*")) + sorted(Path("outputs/train_libero").glob("smolvla_*"))
for run in runs:
    if not (run / "tensorboard").exists():
        continue
    ea = EventAccumulator(str(run / "tensorboard"), size_guidance={"scalars": 0}); ea.Reload()
    if not ea.Tags()["scalars"]:
        continue  # a run that stopped before its first log line
    out[run.name] = {t: [[e.step, round(e.value, 6)] for e in ea.Scalars(t)] for t in ea.Tags()["scalars"]}
    print(run.name, {t: v[-1] for t, v in out[run.name].items() if t in ("train/l1", "train/kl", "train/loss")})
json.dump(out, open(sys.argv[1], "w"))
