#!/usr/bin/env bash
set -euo pipefail

: "${V2_CHECKPOINT:?set V2_CHECKPOINT}"
: "${ANCHOR_CHECKPOINT:?set ANCHOR_CHECKPOINT}"
: "${LDM_CKPT:?set LDM_CKPT}"
: "${PARENT_DESCRIPTOR_CKPT:?set PARENT_DESCRIPTOR_CKPT}"
: "${DESCRIPTOR_KILL_CKPT:?set DESCRIPTOR_KILL_CKPT}"
: "${DESCRIPTOR_AUDIT_SUMMARY:?set DESCRIPTOR_AUDIT_SUMMARY}"

python smoke_test_xcat_good_correspondence_retention_v1.py

python audit_xcat_good_correspondence_retention_v1.py \
  --v2_checkpoint "$V2_CHECKPOINT" \
  --anchor_checkpoint "$ANCHOR_CHECKPOINT" \
  --data_root "${DATA_ROOT:-./xcat_data}" \
  --mask_root "${MASK_ROOT:-./ldm/data/coronal_slice_npz}" \
  --ldm_config "${LDM_CONFIG:-./configs/latent-diffusion/xcat_no_motion.yaml}" \
  --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --save_dir "${SAVE_DIR:-./logs/XCAT_GoodCorrespondenceRetentionAuditV1}" \
  --step "${STEP:-2500}" \
  --seed "${SEED:-20260808}" \
  --bootstrap_samples "${BOOTSTRAP_SAMPLES:-5000}" \
  --num_workers "${NUM_WORKERS:-0}"
