#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

bash scripts/download.sh
python -m method.train_transfer \
  --data data/downloads/synthetic_mil/synthetic_mil.npz \
  --output-dir outputs/synthetic_mil \
  --epochs-source "${EPOCHS_SOURCE:-14}" \
  --epochs-target "${EPOCHS_TARGET:-14}"
bash scripts/evaluate.sh outputs/synthetic_mil
