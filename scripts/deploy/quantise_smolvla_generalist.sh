#!/usr/bin/env bash
# Export the SmolVLA generalist to ONNX, build TensorRT engines for each precision plan, and evaluate
# closed loop on all 8 tasks with the same settings as its PyTorch reference runs (50 episodes per task,
# re-plan every 10 actions). The SmolVLA counterpart of quantise_act_specialists.sh.
#
#   bash scripts/deploy/quantise_smolvla_generalist.sh                          # all 8 tasks
#   bash scripts/deploy/quantise_smolvla_generalist.sh object_butter            # a subset, by task key
#   PLAN=fp16 M=10 bash scripts/deploy/quantise_smolvla_generalist.sh           # settings, see below
#
# Settings: CHECKPOINT (default: the final 60k checkpoint), PLAN (precision plan evaluated closed loop,
# default fp16; see skill_pipeline.deploy.smolvla_precision.PLANS), M (episodes per task, default 50).
#
# Writes:
#   outputs/deploy/<run>_<step>/                   prefix.onnx, expert.onnx, export.json, <plan>/, quantise_results.json
#   outputs/demo_libero/<task>_<run>_<step>_trt-<plan>/   the closed-loop run on the engines
# The PyTorch reference is the existing outputs/demo_libero/<task>_<run>_<step>/.
# Steps already done (export.json, the plan's engines) are skipped, so the script can be re-run.
set -euo pipefail
cd "$(dirname "$0")/../.."

CHECKPOINT=${CHECKPOINT:-outputs/train_libero/smolvla_8tasks_alldemos_chunk50_seed0_run5/checkpoints/060000/pretrained_model}
PLAN=${PLAN:-fp16}
M=${M:-50}

ckpt_dir=$(realpath "$CHECKPOINT")
run=$(basename "$(dirname "$(dirname "$(dirname "$ckpt_dir")")")")   # .../<run>/checkpoints/<step>/pretrained_model
step=$(basename "$(dirname "$ckpt_dir")")
export_dir=outputs/deploy/${run}_${step}
echo "################ SmolVLA ${run} step ${step}, plan ${PLAN}"

# 1. ONNX export + parity check (both networks)
if [ ! -f "$export_dir/export.json" ]; then
  python scripts/deploy/export_smolvla_onnx.py --checkpoint "$CHECKPOINT" --out "$export_dir"
fi

# 2. precision variant, engines, action error and latency vs PyTorch
if [ ! -f "$export_dir/$PLAN/expert.engine" ]; then
  python scripts/deploy/quantise_smolvla.py --export-dir "$export_dir" --plans "$PLAN"
fi

# 3. closed loop on the engines: the same launcher (and settings) as the PyTorch evaluation
CHECKPOINT="$CHECKPOINT" ENGINE="$export_dir/$PLAN" M="$M" bash scripts/eval/evaluate_smolvla_generalist.sh "$@"
