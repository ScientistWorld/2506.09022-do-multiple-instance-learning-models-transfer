#!/bin/bash
# World-difficulty calibration (gym maintenance). For each world config:
# build the public data into tmp/calib/<cfg>/data, train the reference and the
# paper's comparison rows, and score them on that config's hidden sets and
# public dev tasks. Resumable: configs with scores are skipped.
# EXTRA=1 also trains the hand-written pooled check and the tuned
# from-scratch check.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-1}"
CONFIGS="${CONFIGS:-s150 s200 s250 s300 s200f}"
for cfg in $CONFIGS; do
  D=tmp/calib/$cfg
  if [ -f "$D/scores_test.json" ] && [ -f "$D/scores_train.json" ]; then
    echo "[calib] skip $cfg"; continue
  fi
  mkdir -p "$D"
  echo "===== [calib] $cfg $(date +%H:%M:%S)"
  python -m eval.test.build_public --config "$cfg" --out "$D/data" > "$D/build.log" 2>&1 || { echo "[calib] build failed"; tail -20 "$D/build.log"; continue; }
  python -m method.train_transfer --data-root "$D/data" --output-root "$D/outputs" --with-baselines > "$D/ref.log" 2>&1 || { echo "[calib] ref failed"; tail -30 "$D/ref.log"; }
  grep -E "source val accuracy" "$D/ref.log"
  if [ "${EXTRA:-0}" = 1 ]; then
    python redteam/v2/meanpool.py --data-root "$D/data" --output-root "$D/outputs" --method-name check_meanpool_logreg > "$D/meanpool.log" 2>&1 || tail -20 "$D/meanpool.log"
    python -m method.train_transfer --data-root "$D/data" --output-root "$D/outputs" --method-name check_scratch_tuned \
      --no-source-pretraining --lr 1e-3 --target-max-epochs 60 --target-min-epochs 10 --target-patience 15 > "$D/scratch.log" 2>&1 || tail -20 "$D/scratch.log"
  fi
  python -m eval.test.evaluate --config "$cfg" --outputs-root "$D/outputs" --fixed-path "$D/fixed_test.npz" \
    --freeze-baselines "$D/outputs/_baselines" --output "$D/scores_test.json" > "$D/eval_test.log" 2>&1 || { echo "[calib] eval test failed"; tail -30 "$D/eval_test.log"; }
  python -m eval.train.evaluate --data-root "$D/data" --outputs-root "$D/outputs" --fixed-path "$D/fixed_train.npz" \
    --freeze-baselines "$D/outputs/_baselines" --output "$D/scores_train.json" > "$D/eval_train.log" 2>&1 || { echo "[calib] eval train failed"; tail -30 "$D/eval_train.log"; }
  echo "[calib] $cfg scored $(date +%H:%M:%S)"
  rm -rf "$D/outputs/_baselines"
done
python redteam/v2/calib_summary.py tmp/calib > redteam/v2/calibration_summary.md
cat redteam/v2/calibration_summary.md
