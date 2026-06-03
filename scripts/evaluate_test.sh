#!/bin/bash
# Held-out test-slice evaluation. Reads the same method prediction artifacts
# as the train slice and writes scoring/scores_test.json.

set -euo pipefail

cd /home/user

mkdir -p scoring

PRED_DIR="${1:-outputs/synthetic_mil}"
python -m eval.test.evaluate \
  --pred-dir "$PRED_DIR" \
  --output scoring/scores_test.json \
  --train-scores scoring/scores_train.json
