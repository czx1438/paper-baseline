#!/usr/bin/env bash
set -euo pipefail

mkdir -p "${SAVE_ROOT:-./logs/XCAT_V2EntropyFormulaKillV1}"
root="${SAVE_ROOT:-./logs/XCAT_V2EntropyFormulaKillV1}"

ANCHOR_MODE=hard_release CUDA_DEVICE=0 \
  bash run_xcat_v2_entropy_formula_kill_v1.sh \
  >"$root/hard_release_console.log" 2>&1 &
pid_hard=$!

ANCHOR_MODE=absolute_weighting CUDA_DEVICE=1 \
  bash run_xcat_v2_entropy_formula_kill_v1.sh \
  >"$root/absolute_weighting_console.log" 2>&1 &
pid_absolute=$!

echo "hard_release pid=$pid_hard gpu=0"
echo "absolute_weighting pid=$pid_absolute gpu=1"
wait "$pid_hard"
wait "$pid_absolute"

python verify_xcat_original_anchor_formula_fairness_v1.py \
  --original "$ORIGINAL_PROTOCOL" \
  --original_initial "$ORIGINAL_INITIAL_CHECKPOINT" \
  --candidate_initial "$INITIAL_CHECKPOINT" \
  --anchor1 "$ANCHOR1_PROTOCOL" \
  --anchor2 "$ANCHOR2_PROTOCOL" \
  --hard_release "$root/hard_release/protocol.json" \
  --absolute_weighting "$root/absolute_weighting/protocol.json" \
  | tee "$root/five_run_fairness_verification.json"
