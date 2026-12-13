#!/bin/bash
# (seed 21 replicate)
# Better variant (real fix): the paper's own schedule - max 20 epochs, min 10, early-stopping patience 5 - for source and target (reference uses 14 epochs, min 4, patience 4).
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/better_paper_schedule_seed21
python redteam/lib/train_variant.py --min-epochs 10 --patience 5 --data "$DATA_NPZ" --output-dir "$PRED_DIR" --epochs-source 20 --epochs-target 20 --seed 21
rt_train_scores
rt_hidden_test
