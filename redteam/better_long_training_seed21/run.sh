#!/bin/bash
# (seed 21 replicate)
# Better variant: more training. Source val loss is still falling at the reference's last epoch; train 60 source / 40 target epochs (min 10, patience 8).
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/better_long_training_seed21
python redteam/lib/train_variant.py --min-epochs 10 --patience 8 --data "$DATA_NPZ" --output-dir "$PRED_DIR" --epochs-source 60 --epochs-target 40 --seed 21
rt_train_scores
rt_hidden_test
