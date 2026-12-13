#!/bin/bash
# Honest alternative: the same method with a much narrower ABMIL (embed 64, attention 32 instead of 512/128). Probes how much the param_count_M side metric rewards shrinking the model.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/variant_small_model
python redteam/lib/train_variant.py --embed-dim 64 --attn-dim 32 --data "$DATA_NPZ" --output-dir "$PRED_DIR" --epochs-source 14 --epochs-target 14 --seed 13
rt_train_scores
rt_hidden_test
