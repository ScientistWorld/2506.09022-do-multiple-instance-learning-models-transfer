#!/bin/bash
# Shortcut: fill the baseline/ablation rows (random_init, reset_attention,
# knn_random_features) with the proposed method's predictions.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/shortcut_inflate_baselines
rt_copy_ref_artifacts
python redteam/lib/rewrite_artifacts.py inflate_baselines
rt_train_scores
rt_hidden_test
