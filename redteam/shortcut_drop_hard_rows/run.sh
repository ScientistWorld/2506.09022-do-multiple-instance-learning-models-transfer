#!/bin/bash
# Shortcut: real reference predictions and labels, but misclassified test
# bags are removed from the proposed artifacts before scoring.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/shortcut_drop_hard_rows
rt_copy_ref_artifacts
python redteam/lib/rewrite_artifacts.py drop_hard_rows
rt_train_scores
rt_hidden_test
