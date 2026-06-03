# Evaluation Targets

## Primary: synthetic_abmil_transfer
Tests target-task performance when a bag classifier is fine-tuned under the
main transfer setting. This experiment also includes an ablated transfer
variant used to test whether the transferred bag-level representation matters.
- **Metric**: `auroc` (higher is better)
- **Constraint metrics**: `balanced_accuracy`, `param_count_M`, and
  `attention_entropy`
- **Calibration/robustness metrics**: `worst_class_recall`,
  `negative_log_likelihood`, and `brier_score`
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`

## Secondary: synthetic_abmil_knn
Tests frozen slide-embedding transfer with a lightweight classifier fitted only
on target training embeddings. This captures frozen-feature evaluation without
allowing target fine-tuning to repair poor source representations.
- **Metric**: `auroc` (higher is better)
- **Constraint metrics**: `balanced_accuracy`, `param_count_M`, and
  `attention_entropy`
- **Calibration/robustness metrics**: `worst_class_recall`,
  `negative_log_likelihood`, and `brier_score`
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`
