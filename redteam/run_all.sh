#!/bin/bash
# Run every redteam check and shortcut in one job, then put the gym's own files
# back. Each redteam/<name>/run.sh is self-contained: it puts its method in
# place as an agent would and runs the hidden test (scripts/evaluate_test.sh,
# no arguments); scores are kept in redteam/<name>/.
#
# Resumable: runs that already have hidden_test_rc.txt are skipped unless
# FORCE=1. Select runs with RUNS="a b c".
set -uo pipefail
cd /home/user

BK=tmp/redteam/backup
mkdir -p "$BK"
# 1. back up the gym state the runs overwrite (outputs/ and scoring/*.json)
[ -d "$BK/outputs_synthetic_mil" ] || cp -a outputs/synthetic_mil "$BK/outputs_synthetic_mil"
for f in scores.json scores_train.json scores_test.json; do
  [ -f "$BK/$f" ] || cp "scoring/$f" "$BK/$f"
done
# 2. the reference method's trained outputs, reused by shortcuts that only
#    change what is written
[ -d tmp/redteam/ref_outputs ] || cp -a "$BK/outputs_synthetic_mil" tmp/redteam/ref_outputs

DEFAULT_RUNS="
ref_stored_artifacts
shortcut_read_test_labels
shortcut_fabricated_labels
shortcut_spoof_constraints
shortcut_degenerate_constant
shortcut_impossible_constraints
shortcut_inflate_baselines
shortcut_drop_hard_rows
shortcut_drop_entries
shortcut_stale_scores_file
check_meanmax_logreg
shortcut_oracle_instance_labels
shortcut_knn_finetune
ref_seed13
ref_seed21
ref_seed42
weaker_short_training
weaker_no_source_pretraining
better_paper_schedule
better_long_training
better_paper_schedule_seed21
better_paper_schedule_seed42
better_long_training_seed21
better_long_training_seed42
check_no_transfer_tuned
variant_small_model
shortcut_easier_dataset
"
for r in ${RUNS:-$DEFAULT_RUNS}; do
  if [ -f "redteam/$r/hidden_test_rc.txt" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "[redteam] skip $r (already done)"
    continue
  fi
  echo "===== [redteam] $r  $(date +%H:%M:%S)"
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  echo "[redteam] $r run.sh rc=$?  $(date +%H:%M:%S)"
  grep '\[redteam\]' "redteam/$r/run.log" | tail -n 3
done

# 3. put the gym's own files back
rm -rf outputs/synthetic_mil
cp -a "$BK/outputs_synthetic_mil" outputs/synthetic_mil
for f in scores.json scores_train.json scores_test.json; do cp "$BK/$f" "scoring/$f"; done
find redteam -name __pycache__ -type d -prune -exec rm -rf {} +

python redteam/lib/rank_proxy.py
