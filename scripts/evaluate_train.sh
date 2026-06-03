#!/bin/bash
# Visible train-slice evaluation. Reads method prediction artifacts and writes
# scoring/scores_train.json; it does not run or import the method.

set -euo pipefail

cd /home/user

mkdir -p scoring

PRED_DIR="${1:-outputs/synthetic_mil}"
python -m eval.train.evaluate --pred-dir "$PRED_DIR" --output scoring/scores_train.json
