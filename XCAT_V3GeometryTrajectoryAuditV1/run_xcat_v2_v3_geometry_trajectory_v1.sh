#!/usr/bin/env bash

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${DEVICE:-0}"

V2_DIR="${V2_DIR:-./logs/XCAT_CrossScaleDiffusionAnchorLWCAV2/v2_swin_context_r1}"
V3_DIR="${V3_DIR:-./logs/XCAT_ExplicitAttentionGeometryLWCAV3_1/v3_explicit_attention_geometry}"
SAVE_DIR="${SAVE_DIR:-./logs/XCAT_V3GeometryTrajectoryAuditV1}"
STEPS="${STEPS:-500 1000 1500}"
V3_1250_CHECKPOINT="${V3_1250_CHECKPOINT:-$V3_DIR/best_val_heart.pth}"
V2_1250_CHECKPOINT="${V2_1250_CHECKPOINT:-$V2_DIR/best_val_heart.pth}"

mkdir -p "$SAVE_DIR"

python -u audit_xcat_v2_v3_geometry_trajectory_v1.py \
  --v2_dir "$V2_DIR" \
  --v3_dir "$V3_DIR" \
  --save_dir "$SAVE_DIR" \
  --steps $STEPS \
  --v3_1250_checkpoint "$V3_1250_CHECKPOINT" \
  --v2_1250_checkpoint "$V2_1250_CHECKPOINT"

STATUS=$?
echo "[Trajectory audit exit code] $STATUS"
echo "[Terminal remains open]"
exit "$STATUS"
