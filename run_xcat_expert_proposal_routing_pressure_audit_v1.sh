#!/usr/bin/env bash

# Zero-training privileged diagnostic.  Intentionally no top-level `set -e` so
# a failed preflight reports clearly and does not surprise-close an interactive terminal.
set -uo pipefail
export PYTHONUNBUFFERED=1

ROOT_EXPECTED="/root/autodl-tmp/LDM-Morph-main/LDM-Morph-main"
if [ "$(pwd)" != "$ROOT_EXPECTED" ]; then
  echo "[STOP] run from fixed project root: $ROOT_EXPECTED"
  echo "[CURRENT] $(pwd)"
  exit 2
fi

BRANCH="$(git branch --show-current 2>/dev/null || true)"
if [ "$BRANCH" != "research/xcat-v2-anchor-20260815" ]; then
  echo "[STOP] expected branch research/xcat-v2-anchor-20260815, got: $BRANCH"
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/ldmmorph_env/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "[STOP] expected Python environment not executable: $PYTHON_BIN"
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${DEVICE:-0}"
CHECKPOINT="${CHECKPOINT:-./logs/XCAT_SpatialAdaptivePreserveCorrectV1_Rerun5000/v2_swin_context_r1/step_005000.pth}"
SAVE_ROOT="${SAVE_ROOT:-./logs/XCAT_ExpertProposalRoutingPressureAuditV1}"
DATA_ROOT="${DATA_ROOT:-./xcat_data}"
MASK_ROOT="${MASK_ROOT:-./ldm/data/coronal_slice_npz}"
LDM_CONFIG="${LDM_CONFIG:-./configs/latent-diffusion/xcat_no_motion.yaml}"
LDM_CKPT="${LDM_CKPT:-./logs/2026-07-10T23-15-21_xcat-ldm-block0135_vq23/checkpoints/last.ckpt}"
PARENT_DESCRIPTOR_CKPT="${PARENT_DESCRIPTOR_CKPT:-./logs/XCAT_GeometryDescriptorStageA1V1_1/checkpoints/best_validation.pth}"
DESCRIPTOR_KILL_CKPT="${DESCRIPTOR_KILL_CKPT:-./logs/XCAT_EquivariantCountDescriptorKillV1/checkpoints/best_candidate_validation.pth}"
DESCRIPTOR_AUDIT_SUMMARY="${DESCRIPTOR_AUDIT_SUMMARY:-./logs/XCAT_EquivariantCountDescriptorKillV1/audit_fixed_step/summary.json}"
BOOTSTRAP_DRAWS="${BOOTSTRAP_DRAWS:-4000}"
SAVE_FEATURE_NPZ="${SAVE_FEATURE_NPZ:-1}"

REQUIRED=(
  "$CHECKPOINT"
  "$DATA_ROOT"
  "$MASK_ROOT"
  "$LDM_CONFIG"
  "$LDM_CKPT"
  "$PARENT_DESCRIPTOR_CKPT"
  "$DESCRIPTOR_KILL_CKPT"
  "$DESCRIPTOR_AUDIT_SUMMARY"
  "TransModels/XCATSpatialAdaptivePreserveCorrectV1.py"
  "train_xcat_spatial_adaptive_preserve_correct_v1.py"
  "train_xcat_anchor_dose_shuffle_v1.py"
  "xcat_expert_proposal_routing_pressure_common_v1.py"
  "audit_xcat_expert_proposal_routing_pressure_v1.py"
  "smoke_test_xcat_expert_proposal_routing_pressure_v1.py"
)
for item in "${REQUIRED[@]}"; do
  if [ ! -e "$item" ]; then
    echo "[STOP] missing required asset: $item"
    exit 2
  fi
done

echo "============================================================"
echo "XCAT Expert Proposal / Privileged Routing Pressure Audit V1"
echo "ROOT=$(pwd)"
echo "BRANCH=$BRANCH"
echo "COMMIT=$(git rev-parse HEAD 2>/dev/null || true)"
echo "PYTHON=$PYTHON_BIN"
echo "DEVICE=$CUDA_VISIBLE_DEVICES"
echo "CHECKPOINT=$CHECKPOINT"
echo "SAVE_ROOT=$SAVE_ROOT"
echo "Question: do candidate expert proposals add held-out anatomy-routing utility observability?"
echo "Registration training: NONE"
echo "Patient4: LOCKED / NOT READ"
echo "============================================================"

"$PYTHON_BIN" -m py_compile \
  xcat_expert_proposal_routing_pressure_common_v1.py \
  audit_xcat_expert_proposal_routing_pressure_v1.py \
  smoke_test_xcat_expert_proposal_routing_pressure_v1.py
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "[STOP] py_compile failed: $STATUS"
  exit "$STATUS"
fi
echo "[py_compile PASS]"

"$PYTHON_BIN" smoke_test_xcat_expert_proposal_routing_pressure_v1.py
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "[STOP] CPU math/probe smoke failed: $STATUS"
  exit "$STATUS"
fi

"$PYTHON_BIN" -u audit_xcat_expert_proposal_routing_pressure_v1.py \
  --checkpoint "$CHECKPOINT" \
  --data_root "$DATA_ROOT" \
  --mask_root "$MASK_ROOT" \
  --ldm_config "$LDM_CONFIG" \
  --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --save_root "$SAVE_ROOT" \
  --device cuda \
  --ridge_lambda 0.01 \
  --bootstrap_draws "$BOOTSTRAP_DRAWS" \
  --seed 20260808 \
  --body_low_occupancy_threshold 0.05 \
  --save_feature_npz "$SAVE_FEATURE_NPZ"
STATUS=$?

echo "[Audit exit code] $STATUS"
echo "[Output] $SAVE_ROOT/v2_swin_context_r1"
exit "$STATUS"
