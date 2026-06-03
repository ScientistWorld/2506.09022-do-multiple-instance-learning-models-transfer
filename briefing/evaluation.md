# Evaluation Protocol

Evaluation reads prediction artifacts written by a submitted system and does
not import solution code. Each prediction artifact contains target-test labels,
target-test logits, and metadata including the experiment and submission name.

Metrics:

- `auroc`: area under the ROC curve for the binary target task.
- `balanced_accuracy`: balanced target-test classification accuracy.
- `param_count_M`: trainable parameter count in millions; lower is better when
  predictive metrics are otherwise comparable.
- `attention_entropy`: compatibility name for normalized average bag-selection
  entropy; lower values indicate more selective use of instances in a bag.

The primary experiment compares target-task prediction quality across
submission variants under the same data split, resource accounting, and output
format. It also includes a controlled variant intended to test whether the
transferred bag-level information is actually used.

The secondary experiment scores fixed slide-level embeddings using only target
training embeddings for calibration. Evaluation uses written artifacts rather
than rerunning the submitted system.
