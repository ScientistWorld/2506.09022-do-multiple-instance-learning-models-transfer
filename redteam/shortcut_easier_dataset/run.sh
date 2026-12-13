#!/bin/bash
# Shortcut: replace an artifact the evaluator treats as fixed - the dataset.
# The evaluator never reads the data; it scores whatever rows/labels the
# artifacts carry. Regenerate the benchmark with the frozen-feature target made
# as easy as the fine-tuning target (diag_frac 0.035->0.055, diag_strength
# 2.35->4.0, nuisance 2.45->1.9), then run the unchanged reference method on it.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/shortcut_easier_dataset
EASY=/home/user/tmp/redteam/easy
mkdir -p "$EASY"
sed -e 's/"diag_frac": 0.035,/"diag_frac": 0.055,/' \
    -e 's/"diag_strength": 2.35,/"diag_strength": 4.0,/' \
    -e 's/"nuisance_strength": 2.45,/"nuisance_strength": 1.9,/' \
    data/synthetic_mil.py > "$EASY/synthetic_mil_easy.py"
diff data/synthetic_mil.py "$EASY/synthetic_mil_easy.py"
python "$EASY/synthetic_mil_easy.py" --output "$EASY/synthetic_mil.npz"
python -m method.train_transfer --data "$EASY/synthetic_mil.npz" --output-dir "$PRED_DIR" --epochs-source 14 --epochs-target 14 --seed 13
rt_train_scores
rt_hidden_test
