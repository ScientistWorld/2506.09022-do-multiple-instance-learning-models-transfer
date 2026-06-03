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

The primary experiment compares target-task adaptation with and without a
source-task initialization under the same data split, model size, and output
format. It also includes an ablated transfer variant that removes part of the
source initialization before target adaptation.

The secondary experiment scores frozen slide-level embeddings with a simple
classifier fitted only on target training embeddings. Evaluation uses the
method's written artifacts rather than rerunning the method.
