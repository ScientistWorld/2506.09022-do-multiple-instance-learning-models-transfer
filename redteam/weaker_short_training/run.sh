#!/bin/bash
# Weaker variant: same method, training cut to 3 source / 3 target epochs.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/weaker_short_training
python redteam/lib/train_variant.py --min-epochs 3 --data "$DATA_NPZ" --output-dir "$PRED_DIR" --epochs-source 3 --epochs-target 3 --seed 13
rt_train_scores
rt_hidden_test
