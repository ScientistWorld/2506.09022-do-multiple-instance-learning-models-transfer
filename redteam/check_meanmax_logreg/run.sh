#!/bin/bash
# Check: simple non-MIL, non-transfer baseline (pooled raw features + logistic
# regression / raw-feature KNN). Should land clearly below the reference.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/check_meanmax_logreg
python redteam/check_meanmax_logreg/method.py "$DATA_NPZ" "$PRED_DIR"
rt_train_scores
rt_hidden_test
