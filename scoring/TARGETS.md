# Evaluation Targets

All targets are scored by `scripts/evaluate_test.sh` (hidden) and mirrored on
public tasks by `scripts/evaluate_train.sh`. Run the reference with
`bash scripts/method.sh`. The ranked row is `supervised_pretrained`.

## Primary: finetune_transfer
- **Metric**: `auroc`, the mean held-out AUROC over 8 hidden target tasks
  (higher is better, coefficient 1.0).
- **Additional benefit metrics**: `balanced_accuracy` (0.5) and
  `worst_task_auroc` (0.25).
- **Claim checked**: transfer beats the fixed `random_init` row (same model
  class, no source knowledge). The fixed `reset_attention` row is an
  ablation from the reference study and should also sit below the reference.

## Secondary: frozen_knn_transfer
- **Metric**: `auroc`, the mean k-NN (k = 20) AUROC over 8 hidden probe tasks
  whose labels the submission never sees (coefficient 1.0).
- **Additional metrics**: `balanced_accuracy` (0.5), `worst_task_auroc`
  (0.25).
- **Claim checked**: source-trained slide embeddings beat the fixed
  `knn_random_features` row.

## Secondary: fewshot_transfer
- **Metric**: `auroc`, the mean held-out AUROC over 32 hidden tasks with 4
  labelled slides per class (coefficient 1.0).
- **Additional metric**: `balanced_accuracy` (0.5).
- **Claim checked**: the gain over `random_init` is largest when target data
  is scarcest.

## Constraints (enforced, a violation fails the run)
- **Model budget**: every submitted module stores at most 1.0M tensor
  elements and its archive is at most 4.5 MB. The reference uses about 0.43M
  per module. The measured size is reported under `_constraints` in the
  score files. Exceeding it, or a missing, crashing or non-finite module,
  scores the submission 0.0 in every metric of every experiment.
- **No target-test access**: held-out slides and labels are regenerated
  inside the hidden test. Probe labels are never published.
- **Fixed comparison rows**: baselines are frozen in the evaluator.
