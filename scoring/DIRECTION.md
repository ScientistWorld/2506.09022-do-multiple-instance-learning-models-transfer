# Research Direction

## Research Problem
The benchmark studies transfer learning for slide-level multiple-instance
learning under weak supervision. The question is whether knowledge learned by a
bag aggregator on a supervised source task can improve a separate low-data
target task.

## Core Contribution
The paper's contribution is supervised transfer of MIL aggregation behavior,
not a new patch encoder or a larger slide model. Future improvements should
therefore focus on how source-task bag-level learning is transferred and used
for target adaptation.

## Approach Scope
In-bounds work includes changes to MIL aggregation, transfer initialization,
regularization, target adaptation, frozen embedding use, and source-to-target
training schedules. The method must still operate on bags of patch embeddings
and make slide-level predictions from weak slide labels.

## Out of Bounds
Do not replace the task with supervised instance classification, raw-image
training, external pretrained slide encoders, or a non-MIL tabular classifier
over hand-engineered slide statistics. Do not improve scores by adding more
training data or changing the target split.
