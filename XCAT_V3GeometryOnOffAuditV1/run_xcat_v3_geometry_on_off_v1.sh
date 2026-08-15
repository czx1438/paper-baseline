#!/usr/bin/env bash
set -euo pipefail

: "${CHECKPOINT:?set CHECKPOINT to V3 step-1250 or best checkpoint}"
: "${SAVE_DIR:=./logs/XCAT_V3GeometryOnOffAuditV1}"
: "${DEVICE:=0}"

export CUDA_VISIBLE_DEVICES="$DEVICE"
export PYTHONUNBUFFERED=1

for path in \
  "$CHECKPOINT" \
  train_xcat_cc_lwca_v1.py \
  TransModels/XCATCorrespondenceConditionedLWCAV1.py \
  audit_xcat_v3_geometry_on_off_v1.py
do
  if [[ ! -e "$path" ]]; then
    echo "[MISSING] $path" >&2
    exit 2
  fi
done

mkdir -p "$SAVE_DIR"
python audit_xcat_v3_geometry_on_off_v1.py \
  --checkpoint "$CHECKPOINT" \
  --save_dir "$SAVE_DIR" \
  2>&1 | tee "$SAVE_DIR/console.log"
