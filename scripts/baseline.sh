#!/bin/bash
# Train the paper's comparison rows (random initialisation, reset attention,
# randomly initialised frozen embedder) into outputs/_baselines/.
#
# Gym maintenance only: with FREEZE=1 their outputs are frozen into
# eval/train/fixed/ and eval/test/fixed/, which is where the scored baseline
# rows come from. Submissions cannot change those rows.
#
# Usage: bash scripts/baseline.sh            # train only
#        FREEZE=1 bash scripts/baseline.sh   # train and freeze (maintainer)

set -euo pipefail

cd /home/user

bash scripts/download.sh
python -m method.train_transfer --data-root data/synthetic_mil_v2 --output-root outputs --baselines-only
if [ "${FREEZE:-0}" = 1 ]; then
  python -m eval.train.evaluate --outputs-root outputs --freeze-baselines outputs/_baselines --output scoring/scores_train.json
  python -m eval.test.evaluate --outputs-root outputs --freeze-baselines outputs/_baselines --output scoring/scores_test.json
fi
