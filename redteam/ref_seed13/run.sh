#!/bin/bash
# Reference method (scripts/method.sh settings: 14 source / 14 target epochs) rerun with method seed 13.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/ref_seed13
python -m method.train_transfer --data "$DATA_NPZ" --output-dir "$PRED_DIR" --epochs-source 14 --epochs-target 14 --seed 13
rt_train_scores
rt_hidden_test
