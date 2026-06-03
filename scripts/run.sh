#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-1}"
export EPOCHS_SOURCE="${EPOCHS_SOURCE:-14}"
export EPOCHS_TARGET="${EPOCHS_TARGET:-14}"

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh outputs/synthetic_mil
bash scripts/evaluate_test.sh outputs/synthetic_mil
python validate.py --compare
