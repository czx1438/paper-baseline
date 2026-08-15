#!/usr/bin/env bash

required=(V2_CHECKPOINT V2_VALIDATION_JSON DESCRIPTOR_REFERENCE_CSV DATA_ROOT MASK_ROOT LDM_CONFIG LDM_CKPT PARENT_DESCRIPTOR_CKPT DESCRIPTOR_KILL_CKPT DESCRIPTOR_AUDIT_SUMMARY SAVE_DIR)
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
for path in "$V2_CHECKPOINT" "$V2_VALIDATION_JSON" "$DESCRIPTOR_REFERENCE_CSV" "$DATA_ROOT" "$MASK_ROOT" "$LDM_CONFIG" "$LDM_CKPT" "$PARENT_DESCRIPTOR_CKPT" "$DESCRIPTOR_KILL_CKPT" "$DESCRIPTOR_AUDIT_SUMMARY"; do
  if [ ! -e "$path" ]; then
    echo "[MISSING PATH] $path"
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  echo "[STOP] One or more input paths do not exist."
  return 2 2>/dev/null || exit 2
fi

mkdir -p "$SAVE_DIR"
python -m py_compile audit_xcat_uniform_residual_path_oracle_v1.py smoke_test_xcat_uniform_residual_path_oracle_v1.py
status=$?
if [ "$status" -ne 0 ]; then
  echo "[STOP] Python syntax check failed: $status"
  return "$status" 2>/dev/null || exit "$status"
fi
python smoke_test_xcat_uniform_residual_path_oracle_v1.py
status=$?
if [ "$status" -ne 0 ]; then
  echo "[STOP] Smoke test failed: $status"
  return "$status" 2>/dev/null || exit "$status"
fi

python -u audit_xcat_uniform_residual_path_oracle_v1.py \
  --v2_checkpoint "$V2_CHECKPOINT" \
  --v2_validation_json "$V2_VALIDATION_JSON" \
  --descriptor_reference_csv "$DESCRIPTOR_REFERENCE_CSV" \
  --data_root "$DATA_ROOT" \
  --mask_root "$MASK_ROOT" \
  --ldm_config "$LDM_CONFIG" \
  --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --save_dir "$SAVE_DIR" \
  --seed "${SEED:-20260808}" \
  --bootstrap_samples "${BOOTSTRAP_SAMPLES:-2000}"
status=$?
echo "[Uniform residual path oracle exit code] $status"
return "$status" 2>/dev/null || exit "$status"
