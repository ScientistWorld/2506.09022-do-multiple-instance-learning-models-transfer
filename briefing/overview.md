# Overview

This paper asks whether supervised MIL aggregators for pathology slides
transfer across tasks. Its central finding is that initializing a target MIL
model from a supervised pretrained source model improves downstream
fine-tuning and frozen slide-embedding transfer over random initialization,
even across different target tasks.

This workspace reproduces the core fine-tuning claim with a compact ABMIL
benchmark: supervised source pretraining, target fine-tuning, a
random-initialized baseline, an attention-reset ablation, and a separate
frozen-feature KNN transfer setting.
