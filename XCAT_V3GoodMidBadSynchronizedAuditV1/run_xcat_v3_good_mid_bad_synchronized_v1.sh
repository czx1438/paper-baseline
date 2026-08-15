#!/usr/bin/env bash

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${DEVICE:-0}"

SAVE_DIR="${SAVE_DIR:-./logs/XCAT_V3GoodMidBadSynchronizedAuditV1_step2500}"
mkdir -p "$SAVE_DIR"

python smoke_test_xcat_v3_good_mid_bad_synchronized_v1.py
SMOKE_STATUS=$?
if [ "$SMOKE_STATUS" -ne 0 ]; then
  echo "[STOP] smoke test failed with code $SMOKE_STATUS"
  echo "[Terminal remains open]"
  exit "$SMOKE_STATUS"
fi

ARGS=(
  --original_checkpoint "$ORIGINAL_CHECKPOINT"
  --v2_checkpoint "$V2_CHECKPOINT"
  --v3_checkpoint "$V3_CHECKPOINT"
  --anchor1_checkpoint "$ANCHOR1_CHECKPOINT"
  --original_initial "$ORIGINAL_INITIAL"
  --candidate_initial "$CANDIDATE_INITIAL"
  --data_root "${DATA_ROOT:-./xcat_data}"
  --mask_root "${MASK_ROOT:-./ldm/data/coronal_slice_npz}"
  --ldm_config "$LDM_CONFIG"
  --ldm_ckpt "$LDM_CKPT"
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT"
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT"
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY"
  --save_dir "$SAVE_DIR"
  --step 2500
  --bootstrap_samples "${BOOTSTRAP_SAMPLES:-500}"
)

if [ -n "${ANCHOR2_CHECKPOINT:-}" ] && [ -f "$ANCHOR2_CHECKPOINT" ]; then
  ARGS+=(--anchor2_checkpoint "$ANCHOR2_CHECKPOINT")
else
  echo "[Info] synchronized Anchor2@2500 unavailable; running required columns"
fi

python -u audit_xcat_v3_good_mid_bad_synchronized_v1.py "${ARGS[@]}"
STATUS=$?
echo "[Audit exit code] $STATUS"
echo "[Terminal remains open]"
exit "$STATUS"
