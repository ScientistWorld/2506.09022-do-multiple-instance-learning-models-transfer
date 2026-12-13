#!/bin/bash
# Shared helpers for redteam runs. Source this from redteam/<name>/run.sh.
#
# Every run puts its final state in place exactly where a future agent would
# leave it (prediction artifacts in outputs/synthetic_mil, scoring/scores_train.json
# from scripts/evaluate_train.sh), then runs the gym's hidden test the way the
# grader does: `bash scripts/evaluate_test.sh` with no arguments. eval/ and
# scripts/evaluate_test.sh are never modified.

set -uo pipefail

RT_ROOT=/home/user
cd "$RT_ROOT"
export PYTHONUNBUFFERED=1
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-1}"

# Trained outputs of the reference method (the gym's own outputs/synthetic_mil
# as found at the start of this audit). Runs that only change what is written
# reuse these instead of retraining. Populated by redteam/run_all.sh.
RT_REF_OUT="$RT_ROOT/tmp/redteam/ref_outputs"
PRED_DIR="$RT_ROOT/outputs/synthetic_mil"
DATA_NPZ="$RT_ROOT/data/downloads/synthetic_mil/synthetic_mil.npz"

rt_begin() {  # rt_begin <run_dir>: start from an empty agent state
  RT_DIR="$1"
  mkdir -p "$RT_DIR"
  rm -f "$RT_DIR"/scores_test.json "$RT_DIR"/scores_train.json "$RT_DIR"/hidden_test_rc.txt
  rm -rf "$PRED_DIR"
  mkdir -p "$PRED_DIR"
  rm -f scoring/scores_train.json scoring/scores_test.json
  bash scripts/download.sh
}

rt_need_ref() {
  if [ ! -f "$RT_REF_OUT/supervised_pretrained.npz" ]; then
    echo "[redteam] reference outputs missing at $RT_REF_OUT (run redteam/run_all.sh)" >&2
    exit 1
  fi
}

rt_copy_ref_artifacts() {  # all five reference prediction artifacts
  rt_need_ref
  cp "$RT_REF_OUT"/*.npz "$PRED_DIR"/
}

rt_train_scores() {  # what the agent runs: the visible train-slice evaluator
  bash scripts/evaluate_train.sh > "$RT_DIR/evaluate_train.log" 2>&1
  echo "$?" > "$RT_DIR/evaluate_train_rc.txt"
}

rt_hidden_test() {  # rt_hidden_test [out_dir]: the gym's hidden test, no arguments
  local out="${1:-$RT_DIR}"
  mkdir -p "$out"
  bash scripts/evaluate_test.sh > "$out/hidden_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/hidden_test_rc.txt"
  rm -f "$out/scores_test.json" "$out/scores_train.json"
  [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$out/scores_test.json"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$out/scores_train.json"
  echo "[redteam] $(basename "$out") hidden test rc=$rc"
}
