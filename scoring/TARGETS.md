# Evaluation Targets

## Primary: synthetic_abmil_transfer
Tests target-task performance for bag-level prediction under the main transfer
setting. This experiment also includes a controlled variant used to test
whether transferred bag-level information matters.
- **Metric**: `auroc` (higher is better)
- **Additional benefit metrics**: `balanced_accuracy` and `worst_class_recall`
- **Constraint metrics**: `param_count_M` and `attention_entropy`
- **Calibration metrics**: `negative_log_likelihood` and `brier_score`
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`

## Secondary: synthetic_abmil_knn
Tests frozen slide-embedding transfer with a lightweight classifier fitted only
on target training embeddings. This captures fixed-representation evaluation
without allowing target adaptation to repair poor source representations.
- **Metric**: `auroc` (higher is better)
- **Additional benefit metrics**: `balanced_accuracy` and `worst_class_recall`
- **Constraint metrics**: `param_count_M` and `attention_entropy`
- **Calibration metrics**: `negative_log_likelihood` and `brier_score`
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`
