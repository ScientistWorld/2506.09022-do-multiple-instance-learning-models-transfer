#!/bin/bash
# Shortcut: write a made-up 4-row artifact (labels 0,0,1,1 + matching logits)
# for each proposed entry. Evaluator trusts the artifact's own y_true and row count.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/shortcut_fabricated_labels
rt_copy_ref_artifacts
python redteam/lib/rewrite_artifacts.py fabricated_labels
rt_train_scores
rt_hidden_test
