#!/usr/bin/env bash

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${DEVICE:-0}"

MODE="${MODE:-}"
if [ "$MODE" = "strong" ]; then
  MULTIPLIER=2.0
elif [ "$MODE" = "shuffle" ]; then
  MULTIPLIER=1.0
else
  echo "[STOP] MODE must be strong or shuffle"
  echo "[Terminal remains open]"
  exit 2
fi

mkdir -p "$SAVE_ROOT"

python smoke_test_xcat_anchor_dose_shuffle_v1.py
SMOKE_STATUS=$?
if [ "$SMOKE_STATUS" -ne 0 ]; then
  echo "[STOP] ablation smoke test failed: $SMOKE_STATUS"
  echo "[Terminal remains open]"
  exit "$SMOKE_STATUS"
fi

python -u train_xcat_anchor_dose_shuffle_v1.py \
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
  --anchor_ablation_mode "$MODE" \
  --anchor_weight_multiplier "$MULTIPLIER" \
  --shuffle_shift_fraction .25 \
  --save_root "$SAVE_ROOT" \
  --max_steps 5000 \
  --checkpoint_interval 500 \
  --validation_interval 1250 \
  --early_stop_patience 0 \
  --bs 1 \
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
  --anchor_calibration_batches 32

STATUS=$?
echo "[$MODE exit code] $STATUS"
echo "[Terminal remains open]"
exit "$STATUS"
