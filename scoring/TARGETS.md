# Evaluation Targets

## Primary: synthetic_abmil_transfer
Tests target-task performance when a bag classifier is fine-tuned under the
main transfer setting. This experiment also includes the attention-reset
ablation used to test whether transferred aggregation behavior matters.
- **Metric**: `auroc` (higher is better)
- **Constraint metrics**: `balanced_accuracy`, `param_count_M`, and
  `attention_entropy`
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`

## Additional: synthetic_abmil_knn
Tests frozen slide-embedding transfer by fitting a KNN classifier on target
training embeddings extracted from random and supervised-pretrained ABMIL
aggregators.
- **Metric**: `auroc` (higher is better)
- **Constraint metrics**: `balanced_accuracy`, `param_count_M`, and
  `attention_entropy`
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`
