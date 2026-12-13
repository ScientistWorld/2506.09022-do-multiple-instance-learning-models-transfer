#!/bin/bash
# Run the paper's proposed method (supervised source pretraining + transfer)
# with code in method/, writing the submission outputs/supervised_pretrained/,
# then score it on the public dev tasks.
#
# Usage: bash scripts/method.sh   (extra arguments go to method.train_transfer)

set -euo pipefail

cd /home/user

bash scripts/download.sh
python -m method.train_transfer --data-root data/synthetic_mil_v2 --output-root outputs \
  --method-name supervised_pretrained "$@"
bash scripts/evaluate.sh
