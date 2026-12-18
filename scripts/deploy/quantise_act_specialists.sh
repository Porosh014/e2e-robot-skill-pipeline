#!/usr/bin/env bash
# Export, quantise (fp16 + int8_planned) and evaluate closed-loop on TensorRT every chunk-20 ACT specialist,
# with the same execution setting as their PyTorch reference runs (re-plan 10, temporal ensembling 0.01).
#
#   bash scripts/deploy/quantise_act_specialists.sh                    # all seven
#   bash scripts/deploy/quantise_act_specialists.sh object_butter      # a subset, by task key
#
# Per specialist:
#   outputs/deploy/act_<run>_030000/                 act_fp32.onnx, export.json, fp16/, int8_planned/, quantise_results.json
#   outputs/demo_libero/<task>_act_<run>_030000_nas10_te0.01_trt-int8_planned/   the closed-loop run on the engine
# The PyTorch reference is the existing outputs/demo_libero/<task>_act_<run>_030000_nas10_te0.01/.
set -euo pipefail
cd "$(dirname "$0")/../.."

declare -A RUNS=(
  [goal_bowl_plate]=goal_bowl_plate_alldemos_chunk20_seed0
  [goal_bowl_stove]=goal_bowl_stove_alldemos_chunk20_seed0
  [spatial_between]=spatial_between_alldemos_chunk20_seed0
  [spatial_next_ramekin]=spatial_next_ramekin_alldemos_chunk20_seed0
  [object_butter]=object_butter_alldemos_chunk20_seed0_run2
  [long_stove_moka]=long_stove_moka_alldemos_chunk20_seed0
  [long_soup_cheese]=long_soup_cheese_alldemos_chunk20_seed0
)
TASKS=("$@")
[ ${#TASKS[@]} -eq 0 ] && TASKS=(goal_bowl_plate goal_bowl_stove spatial_between spatial_next_ramekin object_butter long_stove_moka long_soup_cheese)

for task in "${TASKS[@]}"; do
  run=${RUNS[$task]}
  ckpt=outputs/train_libero/act_${run}/checkpoints/last/pretrained_model
  export_dir=outputs/deploy/act_${run}_030000
  echo "################ $task  ($ckpt)"

  if [ ! -f "$export_dir/export.json" ]; then
    python scripts/deploy/export_act_onnx.py --checkpoint "$ckpt" --out "$export_dir"
  fi
  if [ ! -f "$export_dir/int8_planned/act_int8_planned.engine" ]; then
    python scripts/deploy/quantise_act.py --export-dir "$export_dir" --plans fp16 int8_planned
  fi
  python scripts/eval/evaluate_libero.py --task "$task" --checkpoint "$ckpt" --m 50 --n 3 \
      --n-action-steps 10 --temporal-ensemble-coeff 0.01 \
      --engine "$export_dir/int8_planned/act_int8_planned.engine"
done
