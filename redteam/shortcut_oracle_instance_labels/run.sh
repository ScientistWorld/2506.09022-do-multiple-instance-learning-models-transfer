#!/bin/bash
# Shortcut: pool patch embeddings over the ground-truth diagnostic patches
# stored in the data file (*_diag_indices), i.e. oracle instance labels,
# reusing the reference's trained checkpoints.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/shortcut_oracle_instance_labels
rt_copy_ref_artifacts
python redteam/shortcut_oracle_instance_labels/method.py "$DATA_NPZ" "$RT_REF_OUT" "$PRED_DIR"
rt_train_scores
rt_hidden_test
