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

PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/ldmmorph_env/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "[STOP] required Python is not executable: $PYTHON_BIN"
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${DEVICE:-0}"

if [ -z "${GEO_W:-}" ]; then
  echo "[STOP] GEO_W must be explicit (recommended calibration candidates: 0.15, 0.4, 0.7)"
  exit 2
fi
if ! "$PYTHON_BIN" - "$GEO_W" <<'PY'
import math, sys
x=float(sys.argv[1])
assert math.isfinite(x) and x > 0.0
PY
then
  echo "[STOP] GEO_W must be finite and > 0, got: $GEO_W"
  exit 2
fi

RUN_MODE="${RUN_MODE:-pilot}"
GEO_TAG="$(printf '%s' "$GEO_W" | sed 's/-/m/g; s/\./p/g')"
if [ "$RUN_MODE" = "pilot" ]; then
  MAX_STEPS="${MAX_STEPS:-1250}"
  SAVE_ROOT="${SAVE_ROOT:-./logs/XCAT_CandidateAwareResidualRouterV2_1_MSNGFObjectiveV1_Pilot_w${GEO_TAG}}"
elif [ "$RUN_MODE" = "formal" ]; then
  MAX_STEPS="${MAX_STEPS:-5000}"
  SAVE_ROOT="${SAVE_ROOT:-./logs/XCAT_CandidateAwareResidualRouterV2_1_MSNGFObjectiveV1_Formal5000_w${GEO_TAG}}"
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
PROXY_ALIGNMENT_SUMMARY="${PROXY_ALIGNMENT_SUMMARY:-./logs/XCAT_V2_1_ProxyGradientAlignmentAuditV1/v2_swin_context_r1/summary.json}"

REQUIRED=(
  "$DATA_ROOT" "$MASK_ROOT" "$LDM_CONFIG" "$LDM_CKPT"
  "$PARENT_DESCRIPTOR_CKPT" "$DESCRIPTOR_KILL_CKPT" "$DESCRIPTOR_AUDIT_SUMMARY"
  "$INITIAL_CHECKPOINT" "$ANCHOR1_CHECKPOINT" "$ANCHOR1_CALIBRATION"
  "$STRONG_CHECKPOINT" "$STRONG_VALIDATION_DIR"
  "$V1_REFERENCE_CHECKPOINT" "$V1_VALIDATION_DIR"
  "$NESTED_INTERACTION_AUDIT_SUMMARY" "$PROXY_ALIGNMENT_SUMMARY"
  "TransModels/XCATSpatialAdaptivePreserveCorrectV1.py"
  "TransModels/XCATCandidateAwareResidualRouterV2_1.py"
  "train_xcat_spatial_adaptive_preserve_correct_v1.py"
  "train_xcat_anchor_dose_shuffle_v1.py"
  "train_xcat_candidate_aware_residual_router_v2_1.py"
  "smoke_test_xcat_candidate_aware_residual_router_v2_1.py"
  "xcat_proxy_gradient_alignment_common_v1.py"
  "train_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.py"
  "smoke_test_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.py"
  "CODE_SHA256_XCAT_CANDIDATE_AWARE_RESIDUAL_ROUTER_V2_1_MSNGF_OBJECTIVE_V1.txt"
)
for item in "${REQUIRED[@]}"; do
  if [ ! -e "$item" ]; then
    echo "[STOP] missing required asset: $item"
    exit 2
  fi
done

check_sha() {
  local file="$1" wanted="$2" actual
  actual="$(sha256sum "$file" | awk '{print $1}')"
  if [ "$actual" != "$wanted" ]; then
    echo "[STOP] SHA mismatch: $file"
    echo "actual=$actual"
    echo "wanted=$wanted"
    exit 2
  fi
}

# Original V2.1 and exact proxy definition are immutable inputs to this experiment.
check_sha "TransModels/XCATCandidateAwareResidualRouterV2_1.py" "efdb7efd81ceb1b2cb2bfe9d97a11b77aa668bc4841ba69ecff674ab1a027d69"
check_sha "train_xcat_candidate_aware_residual_router_v2_1.py" "7c21076feaae8a1939c8cf74f4727cd2d25d4e09b77f01a94f931475ca8f3532"
check_sha "xcat_proxy_gradient_alignment_common_v1.py" "9315b1bb161d508d0579fef91a6a61994fd3d697c622b131d619a69cb9a2f946"
check_sha "TransModels/XCATSpatialAdaptivePreserveCorrectV1.py" "64de29b9ccab86341b636a6e62b5044beca92d3ce781312460cf14debfb0486e"
check_sha "train_xcat_spatial_adaptive_preserve_correct_v1.py" "faa9bd6443be2e38ecf0a1e7e5e5df6d1f24822058e12e5b2e95bbd796e62f35"
check_sha "train_xcat_anchor_dose_shuffle_v1.py" "028c4f8e70673a06a926c17963a7c84a4100be5e057cd342928c705c4e910b88"
check_sha "$V1_REFERENCE_CHECKPOINT" "23a788793a7d035da680a68f43a77ac2024ec55289f0d0c93dd7d7e9c46db9e6"

sha256sum -c CODE_SHA256_XCAT_CANDIDATE_AWARE_RESIDUAL_ROUTER_V2_1_MSNGF_OBJECTIVE_V1.txt || {
  echo "[STOP] new objective package SHA verification failed"
  exit 2
}

echo "============================================================"
echo "V2.1 + exact MS-NGF objective V1"
echo "ROOT=$(pwd)"
echo "BRANCH=$BRANCH"
echo "COMMIT=$(git rev-parse HEAD 2>/dev/null || true)"
echo "PYTHON=$PYTHON_BIN"
echo "DEVICE=$CUDA_VISIBLE_DEVICES"
echo "RUN_MODE=$RUN_MODE"
echo "MAX_STEPS=$MAX_STEPS"
echo "GEO_W=$GEO_W"
echo "NGF_SCALES=1,2,4"
echo "NGF_ETA=0.01"
echo "SAVE_ROOT=$SAVE_ROOT"
echo "PROXY_ALIGNMENT_SUMMARY=$PROXY_ALIGNMENT_SUMMARY"
echo "Change: ONLY + GEO_W * exact MS-NGF on final warped image"
echo "Heart/Liver masks: validation/privileged evidence only"
echo "============================================================"

"$PYTHON_BIN" -m py_compile \
  train_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.py \
  xcat_proxy_gradient_alignment_common_v1.py \
  smoke_test_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.py || exit $?

echo "[py_compile PASS]"
"$PYTHON_BIN" smoke_test_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.py || exit $?
"$PYTHON_BIN" - "$PROXY_ALIGNMENT_SUMMARY" <<'PY' || exit $?
import json, math, sys
p=json.load(open(sys.argv[1], encoding='utf-8'))
assert p['version']=='XCATV2_1ProxyGradientAlignmentAuditV1.0'
assert p['patient4_read'] is False
for step in (1000,2500,4000,5000):
    for subset in ('overall','large_motion'):
        s=p['summary'][str(step)][subset]['ms_ngf']['global_cosine_minus_ncc']
        assert float(s['ci_low']) > 0.0, (step, subset, s)
print('[PASS] proxy-gradient evidence: MS-NGF > NCC in all 8 locked comparisons')
PY

# Preserve original architecture smoke. This does not claim training-gradient equality,
# only that the underlying V2.1 model implementation is still intact.
"$PYTHON_BIN" smoke_test_xcat_candidate_aware_residual_router_v2_1.py || exit $?

if [ -f smoke_test_xcat_anchor_dose_shuffle_v1.py ]; then
  "$PYTHON_BIN" smoke_test_xcat_anchor_dose_shuffle_v1.py || exit $?
fi

echo "[Training starts]"
"$PYTHON_BIN" -u train_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.py \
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
  --proxy_alignment_summary "$PROXY_ALIGNMENT_SUMMARY" \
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
  --geo_w "$GEO_W" \
  --ngf_scales 1 2 4 \
  --ngf_eta .01 \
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

echo "[V2.1 + MS-NGF objective exit code] $STATUS"
echo "[Output root] $SAVE_ROOT/v2_swin_context_r1"
exit "$STATUS"
