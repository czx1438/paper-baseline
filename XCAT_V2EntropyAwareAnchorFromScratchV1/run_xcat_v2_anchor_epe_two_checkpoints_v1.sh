#!/usr/bin/env bash
set -euo pipefail
: "${V2_CHECKPOINT:?set V2_CHECKPOINT}"
: "${ANCHOR_CHECKPOINT:?set ANCHOR_CHECKPOINT}"
: "${STEP:?set STEP}"
: "${DATA_ROOT:=./xcat_data}"
: "${MASK_ROOT:=./ldm/data/coronal_slice_npz}"
: "${LDM_CONFIG:=./configs/latent-diffusion/xcat_no_motion.yaml}"
: "${LDM_CKPT:=./logs/2026-07-10T23-15-21_xcat-ldm-block0135_vq23/checkpoints/last.ckpt}"
: "${PARENT_DESCRIPTOR_CKPT:=./logs/XCAT_GeometryDescriptorStageA1V1_1/checkpoints/best_validation.pth}"
: "${DESCRIPTOR_KILL_CKPT:=./logs/XCAT_EquivariantCountDescriptorKillV1/checkpoints/best_candidate_validation.pth}"
: "${DESCRIPTOR_AUDIT_SUMMARY:=./logs/XCAT_EquivariantCountDescriptorKillV1/audit_fixed_step/summary.json}"
: "${SAVE_DIR:=./logs/XCAT_V2AnchorEPETwoCheckpointAuditV1_step${STEP}}"

python audit_xcat_v2_anchor_epe_two_checkpoints_v1.py \
  --v2_checkpoint "$V2_CHECKPOINT" \
  --anchor_checkpoint "$ANCHOR_CHECKPOINT" \
  --step "$STEP" \
  --data_root "$DATA_ROOT" --mask_root "$MASK_ROOT" \
  --ldm_config "$LDM_CONFIG" --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --save_dir "$SAVE_DIR"
