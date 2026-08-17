#!/usr/bin/env bash

# Privileged offline diagnostic. No top-level set -e so terminal remains visible.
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

echo "[ROOT PASS] $(pwd)"
echo "[BRANCH PASS] $BRANCH"
echo "[COMMIT] $(git rev-parse HEAD 2>/dev/null || true)"

export CUDA_VISIBLE_DEVICES="${DEVICE:-0}"
PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/ldmmorph_env/bin/python}"

CHECKPOINT="${CHECKPOINT:-./logs/XCAT_SpatialAdaptivePreserveCorrectV1_Rerun5000/v2_swin_context_r1/step_005000.pth}"
OUTPUT_DIR="${OUTPUT_DIR:-./logs/XCAT_CurrentExpertPrivilegedRoutingOracleV1/rerun_step005000}"
DATA_ROOT="${DATA_ROOT:-./xcat_data}"
MASK_ROOT="${MASK_ROOT:-./ldm/data/coronal_slice_npz}"
LDM_CONFIG="${LDM_CONFIG:-./configs/latent-diffusion/xcat_no_motion.yaml}"
LDM_CKPT="${LDM_CKPT:-./logs/2026-07-10T23-15-21_xcat-ldm-block0135_vq23/checkpoints/last.ckpt}"
PARENT_DESCRIPTOR_CKPT="${PARENT_DESCRIPTOR_CKPT:-./logs/XCAT_GeometryDescriptorStageA1V1_1/checkpoints/best_validation.pth}"
DESCRIPTOR_KILL_CKPT="${DESCRIPTOR_KILL_CKPT:-./logs/XCAT_EquivariantCountDescriptorKillV1/checkpoints/best_candidate_validation.pth}"
DESCRIPTOR_AUDIT_SUMMARY="${DESCRIPTOR_AUDIT_SUMMARY:-./logs/XCAT_EquivariantCountDescriptorKillV1/audit_fixed_step/summary.json}"
INITIAL_CHECKPOINT="${INITIAL_CHECKPOINT:-./logs/XCAT_CrossScaleDiffusionAnchorLWCAV2/shared_random_step0_v2.pth}"
OPT_STEPS="${OPT_STEPS:-80}"
ROUTER_LR="${ROUTER_LR:-0.15}"
RANDOM_RESTARTS="${RANDOM_RESTARTS:-2}"
RANDOM_LOGIT_STD="${RANDOM_LOGIT_STD:-1.0}"
BOOTSTRAP_REPS="${BOOTSTRAP_REPS:-5000}"

REQUIRED=(
  "$PYTHON_BIN"
  "$CHECKPOINT"
  "$DATA_ROOT"
  "$MASK_ROOT"
  "$LDM_CONFIG"
  "$LDM_CKPT"
  "$PARENT_DESCRIPTOR_CKPT"
  "$DESCRIPTOR_KILL_CKPT"
  "$DESCRIPTOR_AUDIT_SUMMARY"
  "$INITIAL_CHECKPOINT"
  "audit_xcat_current_expert_privileged_routing_oracle_v1.py"
  "xcat_current_expert_privileged_routing_oracle_common_v1.py"
  "smoke_test_xcat_current_expert_privileged_routing_oracle_v1.py"
  "train_xcat_anchor_dose_shuffle_v1.py"
  "train_xcat_spatial_adaptive_preserve_correct_v1.py"
  "TransModels/XCATSpatialAdaptivePreserveCorrectV1.py"
)
for item in "${REQUIRED[@]}"; do
  if [ ! -e "$item" ]; then
    echo "[STOP] missing required asset: $item"
    exit 2
  fi
done

if [ -e "$OUTPUT_DIR/summary.json" ]; then
  echo "[STOP] completed output already exists: $OUTPUT_DIR/summary.json"
  exit 2
fi
mkdir -p "$OUTPUT_DIR"

echo "============================================================"
echo "XCAT Current-Expert Privileged Routing Oracle V1"
echo "DEVICE=$CUDA_VISIBLE_DEVICES"
echo "CHECKPOINT=$CHECKPOINT"
echo "CHECKPOINT_SHA256=$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "OPT_STEPS=$OPT_STEPS ROUTER_LR=$ROUTER_LR RANDOM_RESTARTS=$RANDOM_RESTARTS"
echo "All network weights frozen. Only per-pair 16x16x4 routing logits are optimized."
echo "Heart mask = privileged oracle objective/judge on patient2 only. Patient4 remains locked."
echo "============================================================"

"$PYTHON_BIN" -m py_compile \
  audit_xcat_current_expert_privileged_routing_oracle_v1.py \
  xcat_current_expert_privileged_routing_oracle_common_v1.py \
  smoke_test_xcat_current_expert_privileged_routing_oracle_v1.py
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "[STOP] py_compile failed: $STATUS"
  exit "$STATUS"
fi
echo "[py_compile PASS]"

"$PYTHON_BIN" smoke_test_xcat_current_expert_privileged_routing_oracle_v1.py
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "[STOP] privileged routing smoke failed: $STATUS"
  exit "$STATUS"
fi

# Fast project import preflight before the expensive 171-pair audit.
"$PYTHON_BIN" - <<'PY'
import train_xcat_anchor_dose_shuffle_v1
import train_xcat_spatial_adaptive_preserve_correct_v1
import TransModels.XCATSpatialAdaptivePreserveCorrectV1
print('[Project import preflight PASS]')
PY
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "[STOP] project import preflight failed: $STATUS"
  exit "$STATUS"
fi

echo "[Oracle audit starts]"
"$PYTHON_BIN" -u audit_xcat_current_expert_privileged_routing_oracle_v1.py \
  --checkpoint "$CHECKPOINT" \
  --output_dir "$OUTPUT_DIR" \
  --data_root "$DATA_ROOT" \
  --mask_root "$MASK_ROOT" \
  --ldm_config "$LDM_CONFIG" \
  --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --initial_checkpoint "$INITIAL_CHECKPOINT" \
  --num_workers 0 \
  --require_step 5000 \
  --opt_steps "$OPT_STEPS" \
  --router_lr "$ROUTER_LR" \
  --random_restarts "$RANDOM_RESTARTS" \
  --random_logit_std "$RANDOM_LOGIT_STD" \
  --grad_clip 5.0 \
  --topology_neg_tolerance 1e-7 \
  --bootstrap_reps "$BOOTSTRAP_REPS" \
  --bootstrap_seed 20260816 \
  --replay_tolerance 2e-6
STATUS=$?

echo "[Oracle exit code] $STATUS"
echo "[Output] $OUTPUT_DIR"
echo "[Terminal remains open]"
exit "$STATUS"
