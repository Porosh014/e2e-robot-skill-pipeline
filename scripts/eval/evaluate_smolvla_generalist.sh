#!/usr/bin/env bash
# Evaluate the SmolVLA generalist on each of the 8 tasks: the SAME checkpoint every time; only the scene
# and its instruction change. 50 episodes per task (~5-8 min each), results like the ACT evaluations.
#
#   bash scripts/eval/evaluate_smolvla_generalist.sh                              # final checkpoint, all 8
#   CHECKPOINT=outputs/train_libero/smolvla_8tasks_alldemos_chunk50_seed0/checkpoints/030000/pretrained_model \
#       bash scripts/eval/evaluate_smolvla_generalist.sh object_butter long_soup_cheese
#
# Extra settings: M (episodes, default 50), N (videos per outcome, default 3),
#                 ENGINE (a TensorRT plan folder from scripts/deploy/quantise_smolvla.py, e.g.
#                 outputs/deploy/smolvla_..._060000/fp16; default: run the network in PyTorch).
# Results: outputs/demo_libero/<task>_smolvla_8tasks_..._<step>_.../summary.json, then a table at the end.
set -uo pipefail
cd "$(dirname "$0")/../.."

CHECKPOINT=${CHECKPOINT:-outputs/train_libero/smolvla_8tasks_alldemos_chunk50_seed0/checkpoints/last/pretrained_model}
M=${M:-50}
N=${N:-3}
ENGINE=${ENGINE:-}
ENGINE_ARGS=()
[ -n "$ENGINE" ] && ENGINE_ARGS=(--engine "$ENGINE")
TASKS=("$@")
if [ ${#TASKS[@]} -eq 0 ]; then
  TASKS=(goal_bowl_stove goal_bowl_plate spatial_between spatial_next_ramekin
         object_cream_cheese object_butter long_stove_moka long_soup_cheese)
fi
[ -d "$CHECKPOINT" ] || { echo "no checkpoint at $CHECKPOINT"; exit 1; }

summaries=()
for task in "${TASKS[@]}"; do
  echo "$(date '+%F %T')  evaluate ${task}"
  tmp=$(mktemp)   # progress is shown live AND kept, to find the summary path afterwards
  python scripts/eval/evaluate_libero.py --task "$task" --checkpoint "$CHECKPOINT" --m "$M" --n "$N" \
      "${ENGINE_ARGS[@]}" 2>&1 | tee "$tmp"
  out=$(grep -o 'outputs/demo_libero/[^ ,]*/summary.json' "$tmp" | tail -1)
  rm -f "$tmp"
  [ -n "$out" ] && summaries+=("$out") || echo "  FAILED ${task}"
done

echo
python - "${summaries[@]}" <<'EOF'
import json, sys
print(f"{'task':22s} {'success':>8s} {'95% CI':>12s}   failure stages")
for p in sys.argv[1:]:
    s = json.load(open(p))
    lo, hi = s["ci95"]
    stages = {k: v for k, v in s["failure_stages"].items() if k != "success" and v}
    print(f"{s['task']:22s} {s['success_rate']:8.0%} {lo:5.0%} – {hi:4.0%}   {stages}")
EOF
