#!/usr/bin/env bash

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${DEVICE:-0}"
SAVE_DIR="${SAVE_DIR:-./logs/XCAT_ResidualAdaptiveTrustAnchorDiagnosticV1}"
mkdir -p "$SAVE_DIR"

REQUIRED_FILES=(
  "$V2_CHECKPOINT_2500"
  "$ANCHOR1_CHECKPOINT_2500"
  "$V2_CHECKPOINT_5000"
  "$ANCHOR1_CHECKPOINT_5000"
  "$STRONG_CHECKPOINT_2500"
  "$STRONG_CHECKPOINT_5000"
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

python smoke_test_xcat_residual_adaptive_trust_anchor_v1.py
SMOKE_STATUS=$?
if [ "$SMOKE_STATUS" -ne 0 ]; then
  echo "[STOP] smoke test failed with code $SMOKE_STATUS"
  echo "[Terminal remains open]"
  exit "$SMOKE_STATUS"
fi

python -u audit_xcat_residual_adaptive_trust_anchor_v1.py \
  --v2_checkpoint_2500 "$V2_CHECKPOINT_2500" \
  --anchor1_checkpoint_2500 "$ANCHOR1_CHECKPOINT_2500" \
  --v2_checkpoint_5000 "$V2_CHECKPOINT_5000" \
  --anchor1_checkpoint_5000 "$ANCHOR1_CHECKPOINT_5000" \
  --strong_checkpoint_2500 "$STRONG_CHECKPOINT_2500" \
  --strong_checkpoint_5000 "$STRONG_CHECKPOINT_5000" \
  --data_root "${DATA_ROOT:-./xcat_data}" \
  --mask_root "${MASK_ROOT:-./ldm/data/coronal_slice_npz}" \
  --ldm_config "$LDM_CONFIG" \
  --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --save_dir "$SAVE_DIR" \
  --bootstrap_samples "${BOOTSTRAP_SAMPLES:-500}"

STATUS=$?
echo "[Diagnostic exit code] $STATUS"
echo "[Terminal remains open]"
exit "$STATUS"
