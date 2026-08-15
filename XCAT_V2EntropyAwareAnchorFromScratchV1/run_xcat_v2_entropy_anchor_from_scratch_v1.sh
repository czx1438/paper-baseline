#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?set DATA_ROOT}"
: "${MASK_ROOT:?set MASK_ROOT}"
: "${LDM_CONFIG:?set LDM_CONFIG}"
: "${LDM_CKPT:?set LDM_CKPT}"
: "${PARENT_DESCRIPTOR_CKPT:?set PARENT_DESCRIPTOR_CKPT}"
: "${DESCRIPTOR_KILL_CKPT:?set DESCRIPTOR_KILL_CKPT}"
: "${DESCRIPTOR_AUDIT_SUMMARY:?set DESCRIPTOR_AUDIT_SUMMARY}"
: "${INITIAL_CHECKPOINT:?set INITIAL_CHECKPOINT to the exact V2 shared step0}"
: "${SAVE_ROOT:?set SAVE_ROOT}"

MAX_STEPS="${MAX_STEPS:-5000}"
VALIDATION_INTERVAL="${VALIDATION_INTERVAL:-1250}"
MODEL_SEED="${MODEL_SEED:-20260808}"
DATA_SEED="${DATA_SEED:-20260809}"
ANCHOR_TARGET_FRACTION="${ANCHOR_TARGET_FRACTION:-0.10}"
ANCHOR_WARMUP_STEPS="${ANCHOR_WARMUP_STEPS:-500}"
ANCHOR_CALIBRATION_BATCHES="${ANCHOR_CALIBRATION_BATCHES:-32}"

python smoke_test_xcat_cc_lwca_clustered_inference_v1.py
python smoke_test_xcat_cc_lwca_v1.py
python smoke_test_xcat_v2_entropy_anchor_v1.py

python preflight_xcat_cc_lwca_v1.py \
  --data_root "$DATA_ROOT" \
  --ldm_config "$LDM_CONFIG" --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --descriptor_method continued_control \
  --initial_checkpoint "$INITIAL_CHECKPOINT" --seed "$MODEL_SEED"

PYTHONUNBUFFERED=1 python train_xcat_cc_lwca_v1.py \
  --method v2_swin_context_r1 --graph_mode bidirectional_reference \
  --data_root "$DATA_ROOT" --mask_root "$MASK_ROOT" \
  --ldm_config "$LDM_CONFIG" --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --descriptor_method continued_control \
  --initial_checkpoint "$INITIAL_CHECKPOINT" \
  --save_root "$SAVE_ROOT" --max_steps "$MAX_STEPS" \
  --validation_interval "$VALIDATION_INTERVAL" \
  --anchor_target_fraction "$ANCHOR_TARGET_FRACTION" \
  --anchor_warmup_steps "$ANCHOR_WARMUP_STEPS" \
  --anchor_calibration_batches "$ANCHOR_CALIBRATION_BATCHES" \
  --anchor_mode entropy_aware \
  --seed "$MODEL_SEED" --data_seed "$DATA_SEED"
