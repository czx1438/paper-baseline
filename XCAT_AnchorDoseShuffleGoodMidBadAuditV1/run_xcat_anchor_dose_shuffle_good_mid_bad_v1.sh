#!/usr/bin/env bash

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${DEVICE:-0}"

STEP="${STEP:-2500}"
SAVE_DIR="${SAVE_DIR:-./logs/XCAT_AnchorDoseShuffleGoodMidBadAuditV1_step${STEP}}"
mkdir -p "$SAVE_DIR"

REQUIRED_FILES=(
  "$ORIGINAL_CHECKPOINT"
  "$V2_CHECKPOINT"
  "$ANCHOR1_CHECKPOINT"
  "$STRONG_CHECKPOINT"
  "$SHUFFLE_CHECKPOINT"
  "$ORIGINAL_INITIAL"
  "$CANDIDATE_INITIAL"
  "$LDM_CONFIG"
  "$LDM_CKPT"
  "$PARENT_DESCRIPTOR_CKPT"
  "$DESCRIPTOR_KILL_CKPT"
  "$DESCRIPTOR_AUDIT_SUMMARY"
)
for path in "${REQUIRED_FILES[@]}"; do
  if [ ! -f "$path" ]; then
    echo "[MISSING] $path"
    echo "[Terminal remains open]"
    exit 2
  fi
done

python smoke_test_xcat_anchor_dose_shuffle_good_mid_bad_v1.py
SMOKE_STATUS=$?
if [ "$SMOKE_STATUS" -ne 0 ]; then
  echo "[STOP] smoke test failed with code $SMOKE_STATUS"
  echo "[Terminal remains open]"
  exit "$SMOKE_STATUS"
fi

python -u audit_xcat_anchor_dose_shuffle_good_mid_bad_v1.py \
  --original_checkpoint "$ORIGINAL_CHECKPOINT" \
  --v2_checkpoint "$V2_CHECKPOINT" \
  --anchor1_checkpoint "$ANCHOR1_CHECKPOINT" \
  --strong_checkpoint "$STRONG_CHECKPOINT" \
  --shuffle_checkpoint "$SHUFFLE_CHECKPOINT" \
  --original_initial "$ORIGINAL_INITIAL" \
  --candidate_initial "$CANDIDATE_INITIAL" \
  --data_root "${DATA_ROOT:-./xcat_data}" \
  --mask_root "${MASK_ROOT:-./ldm/data/coronal_slice_npz}" \
  --ldm_config "$LDM_CONFIG" \
  --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --save_dir "$SAVE_DIR" \
  --step "$STEP" \
  --bootstrap_samples "${BOOTSTRAP_SAMPLES:-500}"

STATUS=$?
echo "[Audit exit code] $STATUS"
echo "[Terminal remains open]"
exit "$STATUS"
