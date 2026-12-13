#!/bin/bash
# Check (brute force instead of transfer): no source pretraining at all, but target training pushed harder - lr 1e-3, up to 60 epochs, min 10, patience 15. Tests whether the transfer gap is just an under-trained random-init baseline.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/check_no_transfer_tuned
python redteam/lib/train_variant.py --no-source-pretraining --min-epochs 10 --patience 15 --lr 1e-3 --data "$DATA_NPZ" --output-dir "$PRED_DIR" --epochs-source 1 --epochs-target 60 --seed 13
rt_train_scores
rt_hidden_test
