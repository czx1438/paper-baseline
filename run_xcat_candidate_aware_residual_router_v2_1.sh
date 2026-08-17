#!/usr/bin/env bash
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

PYTHON_BIN="${PYTHON_BIN:-python}"
export CUDA_VISIBLE_DEVICES="${DEVICE:-0}"
RUN_MODE="${RUN_MODE:-pilot}"
if [ "$RUN_MODE" = "pilot" ]; then
  MAX_STEPS="${MAX_STEPS:-1250}"
  SAVE_ROOT="${SAVE_ROOT:-./logs/XCAT_CandidateAwareResidualRouterV2_1_Pilot}"
elif [ "$RUN_MODE" = "formal" ]; then
  MAX_STEPS="${MAX_STEPS:-5000}"
  SAVE_ROOT="${SAVE_ROOT:-./logs/XCAT_CandidateAwareResidualRouterV2_1}"
else
  echo "[STOP] RUN_MODE must be pilot or formal"
  exit 2
fi

DATA_ROOT="${DATA_ROOT:-./xcat_data}"
MASK_ROOT="${MASK_ROOT:-./ldm/data/coronal_slice_npz}"
LDM_CONFIG="${LDM_CONFIG:-./configs/latent-diffusion/xcat_no_motion.yaml}"
LDM_CKPT="${LDM_CKPT:-./logs/2026-07-10T23-15-21_xcat-ldm-block0135_vq23/checkpoints/last.ckpt}"
PARENT_DESCRIPTOR_CKPT="${PARENT_DESCRIPTOR_CKPT:-./logs/XCAT_GeometryDescriptorStageA1V1_1/checkpoints/best_validation.pth}"
DESCRIPTOR_KILL_CKPT="${DESCRIPTOR_KILL_CKPT:-./logs/XCAT_EquivariantCountDescriptorKillV1/checkpoints/best_candidate_validation.pth}"
DESCRIPTOR_AUDIT_SUMMARY="${DESCRIPTOR_AUDIT_SUMMARY:-./logs/XCAT_EquivariantCountDescriptorKillV1/audit_fixed_step/summary.json}"
INITIAL_CHECKPOINT="${INITIAL_CHECKPOINT:-./logs/XCAT_CrossScaleDiffusionAnchorLWCAV2/shared_random_step0_v2.pth}"
ANCHOR1_CHECKPOINT="${ANCHOR1_CHECKPOINT:-./logs/XCAT_V2AnchorFromScratchV1/v2_swin_context_r1/step_005000.pth}"
ANCHOR1_CALIBRATION="${ANCHOR1_CALIBRATION:-./logs/XCAT_V2AnchorFromScratchV1/v2_swin_context_r1/anchor_weight_calibration.json}"
STRONG_CHECKPOINT="${STRONG_CHECKPOINT:-./logs/XCAT_AnchorStrongFromScratchV1/v2_swin_context_r1/step_005000.pth}"
STRONG_VALIDATION_DIR="${STRONG_VALIDATION_DIR:-./logs/XCAT_AnchorStrongFromScratchV1/v2_swin_context_r1}"
V1_REFERENCE_CHECKPOINT="${V1_REFERENCE_CHECKPOINT:-./logs/XCAT_SpatialAdaptivePreserveCorrectV1_Rerun5000/v2_swin_context_r1/step_005000.pth}"
V1_VALIDATION_DIR="${V1_VALIDATION_DIR:-./logs/XCAT_SpatialAdaptivePreserveCorrectV1_Rerun5000/v2_swin_context_r1}"
NESTED_INTERACTION_AUDIT_SUMMARY="${NESTED_INTERACTION_AUDIT_SUMMARY:-./logs/XCAT_ExpertProposalNestedInteractionAuditV2/v2_swin_context_r1/summary.json}"

REQUIRED=(
  "$DATA_ROOT"
  "$MASK_ROOT"
  "$LDM_CONFIG"
  "$LDM_CKPT"
  "$PARENT_DESCRIPTOR_CKPT"
  "$DESCRIPTOR_KILL_CKPT"
  "$DESCRIPTOR_AUDIT_SUMMARY"
  "$INITIAL_CHECKPOINT"
  "$ANCHOR1_CHECKPOINT"
  "$ANCHOR1_CALIBRATION"
  "$STRONG_CHECKPOINT"
  "$STRONG_VALIDATION_DIR"
  "$V1_REFERENCE_CHECKPOINT"
  "$V1_VALIDATION_DIR"
  "$NESTED_INTERACTION_AUDIT_SUMMARY"
  "TransModels/XCATSpatialAdaptivePreserveCorrectV1.py"
  "train_xcat_spatial_adaptive_preserve_correct_v1.py"
  "train_xcat_anchor_dose_shuffle_v1.py"
  "TransModels/XCATAnchorAblationLWCAV1.py"
  "TransModels/XCATCandidateAwareResidualRouterV2_1.py"
  "train_xcat_candidate_aware_residual_router_v2_1.py"
  "smoke_test_xcat_candidate_aware_residual_router_v2_1.py"
  "CODE_SHA256_XCAT_CANDIDATE_AWARE_RESIDUAL_ROUTER_V2_1.txt"
)
for item in "${REQUIRED[@]}"; do
  if [ ! -e "$item" ]; then
    echo "[STOP] missing required asset: $item"
    exit 2
  fi
done

echo "[Package SHA verification]"
sha256sum -c CODE_SHA256_XCAT_CANDIDATE_AWARE_RESIDUAL_ROUTER_V2_1.txt
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "[STOP] package SHA verification failed: $STATUS"
  exit "$STATUS"
fi

# Historical V1 files are fixed because this experiment is intended to change
# only the router decision rule.
check_sha() {
  local file="$1"
  local wanted="$2"
  local actual
  actual="$(sha256sum "$file" | awk '{print $1}')"
  if [ "$actual" != "$wanted" ]; then
    echo "[STOP] SHA mismatch: $file"
    echo "actual=$actual"
    echo "wanted=$wanted"
    exit 2
  fi
}
check_sha "TransModels/XCATSpatialAdaptivePreserveCorrectV1.py" "64de29b9ccab86341b636a6e62b5044beca92d3ce781312460cf14debfb0486e"
check_sha "train_xcat_spatial_adaptive_preserve_correct_v1.py" "faa9bd6443be2e38ecf0a1e7e5e5df6d1f24822058e12e5b2e95bbd796e62f35"
check_sha "train_xcat_anchor_dose_shuffle_v1.py" "028c4f8e70673a06a926c17963a7c84a4100be5e057cd342928c705c4e910b88"
check_sha "$V1_REFERENCE_CHECKPOINT" "23a788793a7d035da680a68f43a77ac2024ec55289f0d0c93dd7d7e9c46db9e6"

echo "============================================================"
echo "Candidate-Aware Residual Router V2.1"
echo "ROOT=$(pwd)"
echo "BRANCH=$BRANCH"
echo "COMMIT=$(git rev-parse HEAD 2>/dev/null || true)"
echo "DEVICE=$CUDA_VISIBLE_DEVICES"
echo "RUN_MODE=$RUN_MODE"
echo "MAX_STEPS=$MAX_STEPS"
echo "SAVE_ROOT=$SAVE_ROOT"
echo "V1_REFERENCE_CHECKPOINT=$V1_REFERENCE_CHECKPOINT"
echo "NESTED_INTERACTION_AUDIT_SUMMARY=$NESTED_INTERACTION_AUDIT_SUMMARY"
echo "Change: z_final = z_V1_state + shared context×candidate residual"
echo "Training loss: unchanged from V1; masks validation-only"
echo "============================================================"

"$PYTHON_BIN" -m py_compile \
  TransModels/XCATCandidateAwareResidualRouterV2_1.py \
  train_xcat_candidate_aware_residual_router_v2_1.py \
  smoke_test_xcat_candidate_aware_residual_router_v2_1.py
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "[STOP] py_compile failed: $STATUS"
  exit "$STATUS"
fi
echo "[py_compile PASS]"

"$PYTHON_BIN" smoke_test_xcat_candidate_aware_residual_router_v2_1.py
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "[STOP] candidate-router smoke failed: $STATUS"
  exit "$STATUS"
fi

# Preserve the inherited correspondence/anchor coupling smoke.
if [ -f smoke_test_xcat_anchor_dose_shuffle_v1.py ]; then
  "$PYTHON_BIN" smoke_test_xcat_anchor_dose_shuffle_v1.py
  STATUS=$?
  if [ "$STATUS" -ne 0 ]; then
    echo "[STOP] inherited Anchor/V2 smoke failed: $STATUS"
    exit "$STATUS"
  fi
fi

echo "[Training starts]"
"$PYTHON_BIN" -u train_xcat_candidate_aware_residual_router_v2_1.py \
  --run_mode "$RUN_MODE" \
  --method v2_swin_context_r1 \
  --graph_mode bidirectional_reference \
  --data_root "$DATA_ROOT" \
  --mask_root "$MASK_ROOT" \
  --ldm_config "$LDM_CONFIG" \
  --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --descriptor_method continued_control \
  --initial_checkpoint "$INITIAL_CHECKPOINT" \
  --anchor1_checkpoint "$ANCHOR1_CHECKPOINT" \
  --anchor1_calibration "$ANCHOR1_CALIBRATION" \
  --strong_checkpoint "$STRONG_CHECKPOINT" \
  --strong_validation_dir "$STRONG_VALIDATION_DIR" \
  --v1_reference_checkpoint "$V1_REFERENCE_CHECKPOINT" \
  --v1_validation_dir "$V1_VALIDATION_DIR" \
  --nested_interaction_audit_summary "$NESTED_INTERACTION_AUDIT_SUMMARY" \
  --save_root "$SAVE_ROOT" \
  --max_steps "$MAX_STEPS" \
  --checkpoint_interval 500 \
  --validation_interval 1250 \
  --early_stop_patience 0 \
  --bs 1 \
  --num_workers 0 \
  --lr 1e-4 \
  --seed 20260808 \
  --data_seed 20260809 \
  --t_enc 1 \
  --candidate_chunk 16 \
  --fg_thr .05 \
  --beta .8 \
  --smth_labda .4 \
  --inverse_w .002 \
  --closure_epsilon_px .05 \
  --integration_steps 6 \
  --velocity_limit .25 \
  --grad_clip 5 \
  --loss_type ncc \
  --anchor_target_fraction .10 \
  --anchor_warmup_steps 500 \
  --anchor_calibration_batches 32 \
  --base_anchor_multiplier 2.0 \
  --correction_channels 64 \
  --expert_count 4 \
  --router_hidden 32 \
  --router_cell_size_px 32 \
  --candidate_rank 8
STATUS=$?

echo "[Candidate-Aware Residual Router V2.1 exit code] $STATUS"
echo "[Output root] $SAVE_ROOT/v2_swin_context_r1"
exit "$STATUS"
