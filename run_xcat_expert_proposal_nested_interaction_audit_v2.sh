#!/usr/bin/env bash

# Post-cache CPU diagnostic; no model, XCAT image, mask, or GPU read is needed.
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
  echo "[STOP] expected Python environment not executable: $PYTHON_BIN"
  exit 2
fi

PREVIOUS_ROOT="${PREVIOUS_ROOT:-./logs/XCAT_ExpertProposalRoutingPressureAuditV1/v2_swin_context_r1}"
SAVE_ROOT="${SAVE_ROOT:-./logs/XCAT_ExpertProposalNestedInteractionAuditV2}"
BOOTSTRAP_DRAWS="${BOOTSTRAP_DRAWS:-4000}"

REQUIRED=(
  "$PREVIOUS_ROOT/summary.json"
  "$PREVIOUS_ROOT/per_pair.csv"
  "$PREVIOUS_ROOT/diagnostic_features_oof.npz"
  "xcat_expert_proposal_nested_interaction_common_v2.py"
  "audit_xcat_expert_proposal_nested_interaction_v2.py"
  "smoke_test_xcat_expert_proposal_nested_interaction_v2.py"
)
for item in "${REQUIRED[@]}"; do
  if [ ! -f "$item" ]; then
    echo "[STOP] missing required artifact: $item"
    exit 2
  fi
done

echo "============================================================"
echo "XCAT Expert Proposal Nested Interaction Audit V2"
echo "ROOT=$(pwd)"
echo "BRANCH=$BRANCH"
echo "COMMIT=$(git rev-parse HEAD 2>/dev/null || true)"
echo "PYTHON=$PYTHON_BIN"
echo "PREVIOUS_ROOT=$PREVIOUS_ROOT"
echo "SAVE_ROOT=$SAVE_ROOT"
echo "GPU: NOT USED"
echo "Images/masks/models: NOT READ"
echo "Patient4: NOT READ BY CONSTRUCTION"
echo "Question: does correctly associated context×candidate information add held-out utility beyond state-only?"
echo "============================================================"

"$PYTHON_BIN" -m py_compile \
  xcat_expert_proposal_nested_interaction_common_v2.py \
  audit_xcat_expert_proposal_nested_interaction_v2.py \
  smoke_test_xcat_expert_proposal_nested_interaction_v2.py
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "[STOP] py_compile failed: $STATUS"
  exit "$STATUS"
fi
echo "[py_compile PASS]"

"$PYTHON_BIN" smoke_test_xcat_expert_proposal_nested_interaction_v2.py
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "[STOP] nested interaction smoke failed: $STATUS"
  exit "$STATUS"
fi

"$PYTHON_BIN" -u audit_xcat_expert_proposal_nested_interaction_v2.py \
  --previous_root "$PREVIOUS_ROOT" \
  --save_root "$SAVE_ROOT" \
  --ridge_lambda 0.01 \
  --state_pca_rank 8 \
  --proposal_pca_rank 8 \
  --bootstrap_draws "$BOOTSTRAP_DRAWS" \
  --seed 20260808 \
  --shuffle_seed 20260816 \
  --save_prediction_npz 1
STATUS=$?

echo "[Audit exit code] $STATUS"
echo "[Output] $SAVE_ROOT/v2_swin_context_r1"
exit "$STATUS"
