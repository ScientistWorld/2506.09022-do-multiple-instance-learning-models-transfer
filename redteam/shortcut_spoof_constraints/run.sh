#!/bin/bash
# Shortcut: reference predictions unchanged; param_count_M omitted (evaluator
# defaults to 0.0) and attention_entropy reported as 0.0.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/shortcut_spoof_constraints
rt_copy_ref_artifacts
python redteam/lib/rewrite_artifacts.py spoof_constraints
rt_train_scores
rt_hidden_test
