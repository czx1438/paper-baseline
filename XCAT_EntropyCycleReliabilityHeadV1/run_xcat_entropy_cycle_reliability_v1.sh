#!/usr/bin/env bash

required_vars=(DATA_ROOT MASK_ROOT TRAJECTORY_AUDIT LDM_CONFIG LDM_CKPT PARENT_DESCRIPTOR_CKPT DESCRIPTOR_KILL_CKPT DESCRIPTOR_AUDIT_SUMMARY SAVE_DIR)
missing=0
for name in "${required_vars[@]}"; do
  if [ -z "${!name:-}" ]; then
    echo "[MISSING ENV] $name"
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  echo "[STOP] Required paths are not fully configured."
  return 2 2>/dev/null || exit 2
fi

for path in "$DATA_ROOT" "$MASK_ROOT" "$TRAJECTORY_AUDIT" "$LDM_CONFIG" "$LDM_CKPT" "$PARENT_DESCRIPTOR_CKPT" "$DESCRIPTOR_KILL_CKPT" "$DESCRIPTOR_AUDIT_SUMMARY"; do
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
python -m py_compile train_audit_xcat_entropy_cycle_reliability_v1.py
status=$?
if [ "$status" -ne 0 ]; then
  echo "[STOP] Python syntax check failed: $status"
  return "$status" 2>/dev/null || exit "$status"
fi
python smoke_test_xcat_entropy_cycle_reliability_v1.py
status=$?
if [ "$status" -ne 0 ]; then
  echo "[STOP] Smoke test failed: $status"
  return "$status" 2>/dev/null || exit "$status"
fi

python -u train_audit_xcat_entropy_cycle_reliability_v1.py \
  --data_root "$DATA_ROOT" \
  --mask_root "$MASK_ROOT" \
  --trajectory_audit "$TRAJECTORY_AUDIT" \
  --ldm_config "$LDM_CONFIG" \
  --ldm_ckpt "$LDM_CKPT" \
  --parent_descriptor_ckpt "$PARENT_DESCRIPTOR_CKPT" \
  --descriptor_kill_ckpt "$DESCRIPTOR_KILL_CKPT" \
  --descriptor_audit_summary "$DESCRIPTOR_AUDIT_SUMMARY" \
  --save_dir "$SAVE_DIR" \
  --seed "${SEED:-20260808}" \
  --candidate_chunk "${CANDIDATE_CHUNK:-16}" \
  --points_per_case "${POINTS_PER_CASE:-4096}" \
  --bootstrap_samples "${BOOTSTRAP_SAMPLES:-1000}" \
  --batch_size "${BATCH_SIZE:-8192}"
status=$?
echo "[Reliability audit exit code] $status"
return "$status" 2>/dev/null || exit "$status"
