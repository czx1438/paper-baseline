#!/usr/bin/env bash
set -euo pipefail

: "${V2_CHECKPOINT:?set V2_CHECKPOINT}"
: "${ANCHOR2_CHECKPOINT:?set ANCHOR2_CHECKPOINT}"
: "${PREVIOUS_BADNESS_SUMMARY:?set PREVIOUS_BADNESS_SUMMARY}"
: "${LDM_CKPT:?set LDM_CKPT}"
: "${PARENT_DESCRIPTOR_CKPT:?set PARENT_DESCRIPTOR_CKPT}"
: "${DESCRIPTOR_KILL_CKPT:?set DESCRIPTOR_KILL_CKPT}"
: "${DESCRIPTOR_AUDIT_SUMMARY:?set DESCRIPTOR_AUDIT_SUMMARY}"

for path in \
  "$V2_CHECKPOINT" "$ANCHOR2_CHECKPOINT" "$PREVIOUS_BADNESS_SUMMARY" \
  "$LDM_CKPT" "$PARENT_DESCRIPTOR_CKPT" "$DESCRIPTOR_KILL_CKPT" \
  "$DESCRIPTOR_AUDIT_SUMMARY"
do
  [[ -f "$path" ]] || { echo "[MISSING] $path" >&2; exit 2; }
done

python smoke_test_xcat_preserve_vs_correct_utility_v1.py

CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}" python -u \
  audit_xcat_preserve_vs_correct_utility_v1.py \
  --v2_checkpoint "$V2_CHECKPOINT" \
  --anchor2_checkpoint "$ANCHOR2_CHECKPOINT" \
  --previous_badness_summary "$PREVIOUS_BADNESS_SUMMARY" \
  --checkpoint_step 5000 \
  --data_root "${DATA_ROOT:-./xcat_data}" \
  --mask_root "${MASK_ROOT:-./ldm/data/coronal_slice_npz}" \
  --ldm_config "${LDM_CONFIG:-./configs/latent-diffusion/xcat_no_motion.yaml}" \
  --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --save_dir "${SAVE_DIR:-./logs/XCAT_PreserveVsCorrectUtilityAuditV1}" \
  --patient 2 \
  --seed 20260808 \
  --candidate_chunk 16 \
  --bootstrap_samples "${BOOTSTRAP_SAMPLES:-1000}"
