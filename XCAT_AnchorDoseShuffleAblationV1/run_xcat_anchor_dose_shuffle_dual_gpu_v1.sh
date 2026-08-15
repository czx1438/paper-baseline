#!/usr/bin/env bash

mkdir -p "$STRONG_SAVE_ROOT" "$SHUFFLE_SAVE_ROOT"

DEVICE=0 MODE=strong SAVE_ROOT="$STRONG_SAVE_ROOT" \
  bash run_xcat_anchor_dose_shuffle_single_v1.sh \
  > "$STRONG_SAVE_ROOT/console.log" 2>&1 &
STRONG_PID=$!

DEVICE=1 MODE=shuffle SAVE_ROOT="$SHUFFLE_SAVE_ROOT" \
  bash run_xcat_anchor_dose_shuffle_single_v1.sh \
  > "$SHUFFLE_SAVE_ROOT/console.log" 2>&1 &
SHUFFLE_PID=$!

echo "Anchor-Strong PID=$STRONG_PID GPU=0"
echo "Anchor-Shuffle PID=$SHUFFLE_PID GPU=1"
echo "$STRONG_PID" > "$STRONG_SAVE_ROOT/pid.txt"
echo "$SHUFFLE_PID" > "$SHUFFLE_SAVE_ROOT/pid.txt"

wait "$STRONG_PID"
STRONG_STATUS=$?
wait "$SHUFFLE_PID"
SHUFFLE_STATUS=$?

echo "Anchor-Strong exit code=$STRONG_STATUS"
echo "Anchor-Shuffle exit code=$SHUFFLE_STATUS"
echo "[Terminal remains open]"
