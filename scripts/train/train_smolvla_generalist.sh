#!/usr/bin/env bash
# Fine-tune ONE SmolVLA generalist on all 8 LIBERO experiment tasks (~14 h on an RTX 5060 Ti).
#
#   nohup bash scripts/train/train_smolvla_generalist.sh > outputs/train_libero/smolvla_generalist.log 2>&1 &
#   tail -f outputs/train_libero/smolvla_generalist.log
#
# Extra arguments go to train_libero.py, e.g. a quick smoke test:
#   bash scripts/train/train_smolvla_generalist.sh --n-demos 10 --steps 300 --out outputs/train_libero/smoke_test
#
# Writes outputs/train_libero/smolvla_8tasks_alldemos_chunk50_seed0/ (checkpoints every 10k steps).
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG=${CONFIG:-configs/libero/smolvla_generalist.json}   # override: CONFIG=my.json bash ...
echo "$(date '+%F %T')  start  SmolVLA generalist  (config ${CONFIG})"
python -u scripts/train/train_libero.py --config "$CONFIG" "$@"   # -u: log lines appear immediately
echo "$(date '+%F %T')  done"
