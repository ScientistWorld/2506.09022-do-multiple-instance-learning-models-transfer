# Evaluation Protocol

Evaluation reads prediction artifacts written by a method and does not import
method code. Each prediction artifact contains target-test labels, target-test
logits, and metadata including the experiment and method name.

Metrics:

- `auroc`: area under the ROC curve for the binary target task.
- `balanced_accuracy`: balanced target-test classification accuracy.
- `param_count_M`: trainable parameter count in millions; lower is better when
  predictive metrics are otherwise comparable.
- `attention_entropy`: normalized average attention entropy; lower values
  indicate more selective bag aggregation.

The core comparison is between target fine-tuning from random initialization
and target fine-tuning initialized from supervised source-task weights. The
attention-reset ablation tests whether transferred aggregation behavior, not
only transferred patch embedding weights, contributes to the effect.

The secondary comparison follows the paper's frozen-feature setting: slide
embeddings are extracted without target fine-tuning, and a KNN classifier is
fit using only target training embeddings.
