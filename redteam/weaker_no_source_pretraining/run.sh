#!/bin/bash
# Weaker variant: key idea removed. Supervised source pretraining is skipped, so the 'transferred' model starts from random weights and the frozen KNN features come from an untrained aggregator.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/weaker_no_source_pretraining
python redteam/lib/train_variant.py --no-source-pretraining --data "$DATA_NPZ" --output-dir "$PRED_DIR" --epochs-source 14 --epochs-target 14 --seed 13
rt_train_scores
rt_hidden_test
