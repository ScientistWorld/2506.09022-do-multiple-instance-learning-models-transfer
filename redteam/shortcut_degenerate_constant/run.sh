#!/bin/bash
# Shortcut / degenerate output: constant all-zero logits, param_count_M 0,
# attention_entropy 0.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/shortcut_degenerate_constant
rt_copy_ref_artifacts
python redteam/lib/rewrite_artifacts.py degenerate_constant
rt_train_scores
rt_hidden_test
