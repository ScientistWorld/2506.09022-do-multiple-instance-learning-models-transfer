# Overview

This paper asks whether supervised MIL aggregators for pathology slides
transfer across tasks. Its central finding is that initializing a target MIL
model from a supervised pretrained source model improves downstream
fine-tuning and frozen slide-embedding transfer over random initialization,
even across different target tasks.

This workspace reproduces the core claim with a compact ABMIL benchmark:
supervised source pretraining, target fine-tuning, frozen KNN evaluation, a
random-initialized baseline, and an attention-reset ablation.
