# Overview

This paper (Shao et al., ICML 2025) asks whether supervised MIL aggregators
for pathology slides transfer across tasks. Its central finding: initialising
a target MIL model from one pretrained on a supervised (pancancer) source
task beats random initialisation, even across organs and task types. It
reports this for end-to-end fine-tuning, for frozen slide embeddings
evaluated with k-NN, and most strongly in few-shot settings. The learned
aggregation (attention) is key to the gain.

This workspace reproduces those claims on a synthetic slide-bag benchmark.
The setup:

- a 24-class source task;
- 14 fine-tuning target tasks, 44 few-shot target tasks and 12 probe tasks;
- an ABMIL reference trained with the paper's recipe;
- fixed `random_init`, `reset_attention` and `knn_random_features`
  comparison rows.

The hidden test scores held-out slides of 8 fine-tuning tasks and 32 few-shot
tasks, plus 8 unpublished probe tasks. All of them are generated inside the
evaluator.
