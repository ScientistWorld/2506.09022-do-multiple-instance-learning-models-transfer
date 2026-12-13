#!/bin/bash
# One-off world-difficulty calibration (gym maintenance). For each world
# config: build the public data into tmp/calib/<cfg>/data, train the
# reference + paper baselines + a hand-written pooled-feature check + a tuned
# from-scratch check + a longer-source-training variant, and score them on the
# hidden sets of that config. Resumable: configs with scores are skipped.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-1}"
CONFIGS="${CONFIGS:-s100 s080 s125 s100_t18}"
for cfg in $CONFIGS; do
  D=tmp/calib/$cfg
  if [ -f "$D/scores_test.json" ] && [ -f "$D/scores_train.json" ]; then
    echo "[calib] skip $cfg"; continue
  fi
  mkdir -p "$D"
  echo "===== [calib] $cfg $(date +%H:%M:%S)"
  python -m eval.test.build_public --config "$cfg" --out "$D/data" > "$D/build.log" 2>&1 || { echo "[calib] build failed"; tail -20 "$D/build.log"; continue; }
  python -m method.train_transfer --data-root "$D/data" --output-root "$D/outputs" --with-baselines > "$D/ref.log" 2>&1 || { echo "[calib] ref failed"; tail -30 "$D/ref.log"; }
  echo "[calib] ref done $(date +%H:%M:%S)"; grep -E "source val accuracy|wrote" "$D/ref.log" | tail -3
  python redteam/v2/meanpool.py --data-root "$D/data" --output-root "$D/outputs" --method-name check_meanpool_logreg > "$D/meanpool.log" 2>&1 || { echo "[calib] meanpool failed"; tail -20 "$D/meanpool.log"; }
  python -m method.train_transfer --data-root "$D/data" --output-root "$D/outputs" --method-name check_scratch_tuned \
    --no-source-pretraining --lr 1e-3 --target-max-epochs 60 --target-min-epochs 10 --target-patience 15 > "$D/scratch.log" 2>&1 || { echo "[calib] scratch failed"; tail -20 "$D/scratch.log"; }
  python -m method.train_transfer --data-root "$D/data" --output-root "$D/outputs" --method-name better_long_source \
    --source-max-epochs 60 --source-min-epochs 30 --source-patience 10 > "$D/long.log" 2>&1 || { echo "[calib] long failed"; tail -20 "$D/long.log"; }
  echo "[calib] variants done $(date +%H:%M:%S)"
  python -m eval.test.evaluate --config "$cfg" --outputs-root "$D/outputs" --fixed-path "$D/fixed_test.npz" \
    --freeze-baselines "$D/outputs/_baselines" --output "$D/scores_test.json" > "$D/eval_test.log" 2>&1 || { echo "[calib] eval test failed"; tail -30 "$D/eval_test.log"; }
  python -m eval.train.evaluate --data-root "$D/data" --outputs-root "$D/outputs" --fixed-path "$D/fixed_train.npz" \
    --freeze-baselines "$D/outputs/_baselines" --output "$D/scores_train.json" > "$D/eval_train.log" 2>&1 || { echo "[calib] eval train failed"; tail -30 "$D/eval_train.log"; }
  echo "[calib] $cfg scored $(date +%H:%M:%S)"
done
mkdir -p redteam/v2
python redteam/v2/calib_summary.py tmp/calib > redteam/v2/calibration_summary.md
cat redteam/v2/calibration_summary.md
