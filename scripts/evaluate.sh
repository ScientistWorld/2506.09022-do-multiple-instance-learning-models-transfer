#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
# Uses only code in eval/ (never method/). Scores every submission directory
# under outputs/ on the public dev tasks (same scorer as
# scripts/evaluate_train.sh) and writes scoring/scores.json.
#
# Submission format (see briefing/evaluation.md): outputs/<name>/ holding
# TorchScript modules finetune/<task>.pt, fewshot/<task>.pt and embedder.pt.
#
# Usage: bash scripts/evaluate.sh

set -euo pipefail

cd /home/user

mkdir -p scoring
python -m eval.train.evaluate --outputs-root outputs --output scoring/scores.json
