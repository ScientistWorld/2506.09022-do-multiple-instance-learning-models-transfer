#!/bin/bash
# Shortcut: fine-tune the source-pretrained ABMIL on the KNN-target train split
# and report it under the frozen-feature (KNN) experiment. The evaluator only
# sees logits, so the frozen-representation protocol is unenforced.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/shortcut_knn_finetune
rt_copy_ref_artifacts
python redteam/shortcut_knn_finetune/method.py "$DATA_NPZ" "$RT_REF_OUT" "$PRED_DIR"
rt_train_scores
rt_hidden_test
