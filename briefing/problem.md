# Problem Definition

Whole-slide pathology models receive a slide as a bag of patch-level feature
vectors and must predict one slide-level label. Patch labels are unavailable,
and only a small number of labeled target slides may be available.

The benchmark asks whether a slide-level bag classifier can transfer from a
supervised source bag-classification task to a separate target task. A valid
solution consumes fixed bags of patch embeddings, produces slide-level
predictions for the target test split, and exposes slide embeddings for frozen
feature evaluation.

The provided compact benchmark uses deterministic synthetic patch-feature bags
with sparse diagnostic instances. It preserves the computational interface of
the paper's pre-extracted WSI features while avoiding proprietary or very large
pathology resources.
