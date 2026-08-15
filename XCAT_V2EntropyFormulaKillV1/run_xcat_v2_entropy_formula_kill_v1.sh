#!/usr/bin/env bash
set -euo pipefail

: "${ANCHOR_MODE:?set ANCHOR_MODE=hard_release or absolute_weighting}"
: "${LDM_CKPT:?set LDM_CKPT}"
: "${PARENT_DESCRIPTOR_CKPT:?set PARENT_DESCRIPTOR_CKPT}"
: "${DESCRIPTOR_KILL_CKPT:?set DESCRIPTOR_KILL_CKPT}"
: "${DESCRIPTOR_AUDIT_SUMMARY:?set DESCRIPTOR_AUDIT_SUMMARY}"
: "${INITIAL_CHECKPOINT:?set INITIAL_CHECKPOINT}"
: "${ORIGINAL_PROTOCOL:?set ORIGINAL_PROTOCOL}"
: "${ORIGINAL_INITIAL_CHECKPOINT:?set ORIGINAL_INITIAL_CHECKPOINT}"
: "${ANCHOR1_PROTOCOL:?set ANCHOR1_PROTOCOL}"
: "${ANCHOR2_PROTOCOL:?set ANCHOR2_PROTOCOL}"

DATA_ROOT="${DATA_ROOT:-./xcat_data}"
MASK_ROOT="${MASK_ROOT:-./ldm/data/coronal_slice_npz}"
LDM_CONFIG="${LDM_CONFIG:-./configs/latent-diffusion/xcat_no_motion.yaml}"
SAVE_ROOT="${SAVE_ROOT:-./logs/XCAT_V2EntropyFormulaKillV1}"
MAX_STEPS="${MAX_STEPS:-5000}"
VALIDATION_INTERVAL="${VALIDATION_INTERVAL:-1250}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

if [[ "$ANCHOR_MODE" != "hard_release" && "$ANCHOR_MODE" != "absolute_weighting" ]]; then
  echo "invalid ANCHOR_MODE=$ANCHOR_MODE" >&2
  exit 2
fi

python smoke_test_xcat_v2_entropy_formula_kill_v1.py

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" python -u train_xcat_cc_lwca_v1.py \
  --method v2_swin_context_r1 \
  --graph_mode bidirectional_reference \
  --anchor_mode "$ANCHOR_MODE" \
  --hard_release_quantile 0.80 \
  --data_root "$DATA_ROOT" \
  --mask_root "$MASK_ROOT" \
  --ldm_config "$LDM_CONFIG" \
  --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --initial_checkpoint "$INITIAL_CHECKPOINT" \
  --fairness_reference_protocol "$ORIGINAL_PROTOCOL" \
  --fairness_reference_initial_checkpoint "$ORIGINAL_INITIAL_CHECKPOINT" \
  --anchor1_reference_protocol "$ANCHOR1_PROTOCOL" \
  --anchor2_reference_protocol "$ANCHOR2_PROTOCOL" \
  --descriptor_method continued_control \
  --save_root "$SAVE_ROOT" \
  --max_steps "$MAX_STEPS" \
  --validation_interval "$VALIDATION_INTERVAL" \
  --checkpoint_interval 500 \
  --seed 20260808 \
  --data_seed 20260809
