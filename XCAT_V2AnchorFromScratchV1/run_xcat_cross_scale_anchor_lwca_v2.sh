#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?set DATA_ROOT}"
: "${MASK_ROOT:?set MASK_ROOT}"
: "${PARENT_DESCRIPTOR_CKPT:?set PARENT_DESCRIPTOR_CKPT}"
: "${DESCRIPTOR_KILL_CKPT:?set DESCRIPTOR_KILL_CKPT}"
: "${DESCRIPTOR_AUDIT_SUMMARY:?set DESCRIPTOR_AUDIT_SUMMARY}"
: "${V1_INITIAL_CHECKPOINT:?set V1_INITIAL_CHECKPOINT to the selected V1/V1.1 shared step-0 file}"

LDM_CONFIG="${LDM_CONFIG:-./configs/latent-diffusion/xcat_no_motion.yaml}"
LDM_CKPT="${LDM_CKPT:-./logs/2026-07-10T23-15-21_xcat-ldm-block0135_vq23/checkpoints/last.ckpt}"
SAVE_ROOT="${SAVE_ROOT:-./logs/XCAT_CrossScaleDiffusionAnchorLWCAV2}"
GRAPH_MODE="${GRAPH_MODE:-bidirectional_reference}"
MAX_STEPS="${MAX_STEPS:-5000}"
VALIDATION_INTERVAL="${VALIDATION_INTERVAL:-1250}"
DESCRIPTOR_METHOD="${DESCRIPTOR_METHOD:-continued_control}"
QUERY_MODE="${QUERY_MODE:-swin_context}"
RUN_ORIGINAL="${RUN_ORIGINAL:-false}"
MODEL_SEED="${MODEL_SEED:-20260808}"
INITIAL_CHECKPOINT="${INITIAL_CHECKPOINT:-$SAVE_ROOT/shared_random_step0_v2.pth}"

case "$QUERY_MODE" in
  swin_context) PRIMARY_METHOD="v2_swin_context_r1" ;;
  fixed_query) PRIMARY_METHOD="v2_fixed_query_r1" ;;
  *) echo "[FATAL] QUERY_MODE must be swin_context or fixed_query" >&2; exit 2 ;;
esac

METHODS="${METHODS:-$PRIMARY_METHOD}"
if [[ "$RUN_ORIGINAL" == "true" ]]; then
  METHODS="$METHODS original_lgca"
fi
for METHOD in $METHODS; do
  case "$METHOD" in
    original_lgca|v2_fixed_query_r1|v2_swin_context_r0|v2_swin_context_r1|v2_swin_context_r1_shuffle) ;;
    *) echo "[FATAL] unsupported V2 method: $METHOD" >&2; exit 2 ;;
  esac
done

python smoke_test_xcat_cc_lwca_clustered_inference_v1.py
python smoke_test_xcat_cc_lwca_v1.py
python build_xcat_cc_lwca_initialization_v1.py \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --reference_initial_checkpoint "$V1_INITIAL_CHECKPOINT" \
  --output "$INITIAL_CHECKPOINT" --seed "$MODEL_SEED" \
  --integration_steps 6 --velocity_limit .25
python preflight_xcat_cc_lwca_v1.py \
  --data_root "$DATA_ROOT" \
  --ldm_config "$LDM_CONFIG" --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --descriptor_method "$DESCRIPTOR_METHOD" \
  --initial_checkpoint "$INITIAL_CHECKPOINT" --seed "$MODEL_SEED"

for METHOD in $METHODS; do
  python train_xcat_cc_lwca_v1.py \
    --method "$METHOD" --graph_mode "$GRAPH_MODE" \
    --data_root "$DATA_ROOT" --mask_root "$MASK_ROOT" \
    --ldm_config "$LDM_CONFIG" --ldm_ckpt "$LDM_CKPT" \
    --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
    --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
    --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
    --initial_checkpoint "$INITIAL_CHECKPOINT" \
    --descriptor_method "$DESCRIPTOR_METHOD" \
    --save_root "$SAVE_ROOT" --max_steps "$MAX_STEPS" \
    --validation_interval "$VALIDATION_INTERVAL" --seed "$MODEL_SEED"
done

echo "[Done] methods=$METHODS query_mode=$QUERY_MODE"
echo "[Protocol] Scale2(r3) -> Scale1(r1) -> Scale0(r1)"
