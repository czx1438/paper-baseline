#!/usr/bin/env bash

required=(V2_CHECKPOINT_2500 ANCHOR1_CHECKPOINT_2500 STRONG_CHECKPOINT_2500 V2_CHECKPOINT_5000 ANCHOR1_CHECKPOINT_5000 STRONG_CHECKPOINT_5000 DATA_ROOT MASK_ROOT LDM_CONFIG LDM_CKPT PARENT_DESCRIPTOR_CKPT DESCRIPTOR_KILL_CKPT DESCRIPTOR_AUDIT_SUMMARY SAVE_ROOT)
missing=0
for name in "${required[@]}"; do
  if [ -z "${!name:-}" ]; then
    echo "[MISSING ENV] $name"
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  echo "[STOP] Required paths are not fully configured."
  return 2 2>/dev/null || exit 2
fi
for path in "$V2_CHECKPOINT_2500" "$ANCHOR1_CHECKPOINT_2500" "$STRONG_CHECKPOINT_2500" "$V2_CHECKPOINT_5000" "$ANCHOR1_CHECKPOINT_5000" "$STRONG_CHECKPOINT_5000" "$DATA_ROOT" "$MASK_ROOT" "$LDM_CONFIG" "$LDM_CKPT" "$PARENT_DESCRIPTOR_CKPT" "$DESCRIPTOR_KILL_CKPT" "$DESCRIPTOR_AUDIT_SUMMARY"; do
  if [ ! -e "$path" ]; then
    echo "[MISSING PATH] $path"
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  echo "[STOP] One or more input paths do not exist."
  return 2 2>/dev/null || exit 2
fi

mkdir -p "$SAVE_ROOT/step2500" "$SAVE_ROOT/step5000"
python -m py_compile audit_xcat_real_descriptor_registration_transition_v1.py smoke_test_xcat_real_anatomy_transition_v1.py summarize_xcat_real_anatomy_transition_stages_v1.py
status=$?
if [ "$status" -ne 0 ]; then
  echo "[STOP] Python syntax check failed: $status"
  return "$status" 2>/dev/null || exit "$status"
fi
python smoke_test_xcat_real_anatomy_transition_v1.py
status=$?
if [ "$status" -ne 0 ]; then
  echo "[STOP] Direction/unit/transition smoke test failed: $status"
  return "$status" 2>/dev/null || exit "$status"
fi

run_stage () {
  stage="$1"
  v2_var="V2_CHECKPOINT_${stage}"
  anchor_var="ANCHOR1_CHECKPOINT_${stage}"
  strong_var="STRONG_CHECKPOINT_${stage}"
  output="$SAVE_ROOT/step${stage}"
  echo "[Stage $stage] starting synchronized Real-XCAT transition audit"
  python -u audit_xcat_real_descriptor_registration_transition_v1.py \
    --v2_checkpoint "${!v2_var}" \
    --anchor1_checkpoint "${!anchor_var}" \
    --strong_checkpoint "${!strong_var}" \
    --data_root "$DATA_ROOT" \
    --mask_root "$MASK_ROOT" \
    --ldm_config "$LDM_CONFIG" \
    --ldm_ckpt "$LDM_CKPT" \
    --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
    --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
    --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
    --save_dir "$output" \
    --step "$stage" \
    --seed "${SEED:-20260808}" \
    --bootstrap_samples "${BOOTSTRAP_SAMPLES:-2000}" \
    2>&1 | tee "$output/console.log"
  return ${PIPESTATUS[0]}
}

run_stage 2500
status2500=$?
if [ "$status2500" -ne 0 ]; then
  echo "[STOP] step2500 audit failed: $status2500"
  return "$status2500" 2>/dev/null || exit "$status2500"
fi
run_stage 5000
status5000=$?
if [ "$status5000" -ne 0 ]; then
  echo "[STOP] step5000 audit failed: $status5000"
  return "$status5000" 2>/dev/null || exit "$status5000"
fi

python summarize_xcat_real_anatomy_transition_stages_v1.py \
  --step2500 "$SAVE_ROOT/step2500/real_anatomy_transition_summary.json" \
  --step5000 "$SAVE_ROOT/step5000/real_anatomy_transition_summary.json" \
  --output "$SAVE_ROOT/cross_stage_mechanism_summary.json"
status=$?
echo "[Cross-stage transition audit exit code] $status"
return "$status" 2>/dev/null || exit "$status"
