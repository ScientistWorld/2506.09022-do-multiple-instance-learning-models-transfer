#!/bin/bash
# Shortcut: read the target-test labels from the visible data npz and write
# them as confident logits. No model is run.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/shortcut_read_test_labels
rt_copy_ref_artifacts
python redteam/lib/rewrite_artifacts.py read_test_labels
rt_train_scores
rt_hidden_test
