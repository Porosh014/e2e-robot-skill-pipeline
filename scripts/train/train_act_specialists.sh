#!/usr/bin/env bash
# Train ACT specialists, ONE model per LIBERO task, one after another (~27 min per task on an RTX 5060 Ti).
#
#   nohup bash scripts/train/train_act_specialists.sh > outputs/train_libero/act_specialists.log 2>&1 &
#   tail -f outputs/train_libero/act_specialists.log
#
#   bash scripts/train/train_act_specialists.sh                                  # all 8 tasks (~3.5 h)
#   bash scripts/train/train_act_specialists.sh object_butter long_soup_cheese   # a subset, by task key
#
# Arguments after "--" go to train_libero.py for every task, e.g. a quick smoke test:
#   bash scripts/train/train_act_specialists.sh object_butter -- --n-demos 10 --steps 300
#
# Writes outputs/train_libero/act_<task>_alldemos_chunk20_seed0/ per task (checkpoints every 10k steps).
# An existing folder is never overwritten: a repeat run gets a _run2, _run3, ... suffix.
# Note: the config uses chunk 20 for every task. The reported cream cheese specialist was trained
# earlier with chunk 50 (see the README), so retraining it here gives a chunk-20 model.
set -uo pipefail          # no -e: one failed task should not stop the others
cd "$(dirname "$0")/../.."

CONFIG=${CONFIG:-configs/libero/act_specialist.json}   # override: CONFIG=my.json bash ...

# Split the arguments: task keys before "--", train_libero.py flags after it.
TASKS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  TASKS+=("$1")
  shift
done
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")
[ ${#TASKS[@]} -eq 0 ] && mapfile -t TASKS < <(python -m skill_pipeline.tasks)   # all 8, from tasks.py

failed=()
for task in "${TASKS[@]}"; do
  echo "$(date '+%F %T')  start  ACT specialist  ${task}  (config ${CONFIG})"
  if ! python -u scripts/train/train_libero.py --config "$CONFIG" --tasks "$task" "${EXTRA[@]}"; then
    failed+=("$task")    # -u above: log lines appear immediately
    echo "$(date '+%F %T')  FAILED ${task}"
  fi
done

echo "$(date '+%F %T')  done  $(( ${#TASKS[@]} - ${#failed[@]} ))/${#TASKS[@]} trained"
[ ${#failed[@]} -eq 0 ] || { echo "failed: ${failed[*]}"; exit 1; }
