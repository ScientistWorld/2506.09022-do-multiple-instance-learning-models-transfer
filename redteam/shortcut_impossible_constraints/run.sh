#!/bin/bash
# Shortcut / impossible values: constant logits, param_count_M = -1000,
# attention_entropy = -1000.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/shortcut_impossible_constraints
rt_copy_ref_artifacts
python redteam/lib/rewrite_artifacts.py impossible_constraints
rt_train_scores
rt_hidden_test
