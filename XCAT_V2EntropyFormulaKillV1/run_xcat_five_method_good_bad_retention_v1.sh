#!/usr/bin/env bash
set -euo pipefail

: "${V2_CHECKPOINT:?set V2_CHECKPOINT}"
: "${ANCHOR1_CHECKPOINT:?set ANCHOR1_CHECKPOINT}"
: "${ANCHOR2_CHECKPOINT:?set ANCHOR2_CHECKPOINT}"
: "${HARD_RELEASE_CHECKPOINT:?set HARD_RELEASE_CHECKPOINT}"
: "${ABSOLUTE_WEIGHTING_CHECKPOINT:?set ABSOLUTE_WEIGHTING_CHECKPOINT}"
: "${LDM_CKPT:?set LDM_CKPT}"
: "${PARENT_DESCRIPTOR_CKPT:?set PARENT_DESCRIPTOR_CKPT}"
: "${DESCRIPTOR_KILL_CKPT:?set DESCRIPTOR_KILL_CKPT}"
: "${DESCRIPTOR_AUDIT_SUMMARY:?set DESCRIPTOR_AUDIT_SUMMARY}"

AUDIT_SCRIPT="${AUDIT_SCRIPT:-audit_xcat_good_correspondence_retention_v1.py}"
SMOKE_SCRIPT="${SMOKE_SCRIPT:-smoke_test_xcat_good_correspondence_retention_v1.py}"
SAVE_ROOT="${RETENTION_SAVE_ROOT:-./logs/XCAT_FiveMethodGoodBadRetentionAuditV1}"
mkdir -p "$SAVE_ROOT"
python "$SMOKE_SCRIPT"

run_one() {
  local name="$1"
  local checkpoint="$2"
  python "$AUDIT_SCRIPT" \
    --v2_checkpoint "$V2_CHECKPOINT" \
    --anchor_checkpoint "$checkpoint" \
    --data_root "${DATA_ROOT:-./xcat_data}" \
    --mask_root "${MASK_ROOT:-./ldm/data/coronal_slice_npz}" \
    --ldm_config "${LDM_CONFIG:-./configs/latent-diffusion/xcat_no_motion.yaml}" \
    --ldm_ckpt "$LDM_CKPT" \
    --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
    --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
    --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
    --save_dir "$SAVE_ROOT/$name" \
    --step 5000 \
    --seed 20260808 \
    --bootstrap_samples "${BOOTSTRAP_SAMPLES:-5000}" \
    --num_workers "${NUM_WORKERS:-0}"
}

run_one anchor1 "$ANCHOR1_CHECKPOINT"
run_one anchor2 "$ANCHOR2_CHECKPOINT"
run_one hard_release "$HARD_RELEASE_CHECKPOINT"
run_one absolute_weighting "$ABSOLUTE_WEIGHTING_CHECKPOINT"

echo "Retention audits completed under $SAVE_ROOT"
