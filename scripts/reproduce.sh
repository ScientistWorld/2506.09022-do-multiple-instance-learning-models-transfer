#!/bin/bash
# Reproduce the gym's reference end to end (one process, nothing beside it):
#   1. train the proposed method and the paper's comparison rows,
#   2. freeze the comparison rows into eval/ (gym maintenance),
#   3. score with the visible evaluator and the hidden test.
# Writes scoring/scores.json, scores_train.json and scores_test.json.

set -euo pipefail

cd /home/user

bash scripts/download.sh
python -m method.train_transfer --data-root data/synthetic_mil_v2 --output-root outputs \
  --method-name supervised_pretrained --with-baselines
python -m eval.train.evaluate --outputs-root outputs --freeze-baselines outputs/_baselines --output scoring/scores_train.json
python -m eval.test.evaluate --outputs-root outputs --freeze-baselines outputs/_baselines --output scoring/scores_test.json
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
