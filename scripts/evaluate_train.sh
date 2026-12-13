#!/bin/bash
# Visible train-side evaluation. Takes no arguments: scores every submission
# directory under outputs/ (plus the fixed baseline rows held in
# eval/train/fixed/) on the public dev tasks and public probe tasks of
# data/synthetic_mil_v2/, and writes scoring/scores_train.json. It runs the
# submitted TorchScript modules; it does not import or rerun the method.

set -euo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores_train.json
python -m eval.train.evaluate --outputs-root outputs --output scoring/scores_train.json
