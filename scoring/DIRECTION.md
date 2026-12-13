# Research Direction

## Research Problem
Transfer learning for slide-level multiple-instance learning under weak
supervision. The question is how knowledge learned from a large labelled
source task of slide bags can best improve new target tasks with few
labelled slides. It also asks how general are the slide representations
learned this way.

## Core Contribution
The reference study's contribution is supervised transfer of a slide-level
bag model, not a new patch encoder or a larger model. Progress should come
from how source knowledge is learned, transferred and adapted.

## Approach Scope
In bounds:
- how the source task is learned (objectives, schedules, regularisation,
  multi-task or hierarchical use of the source labels, use of unlabelled
  bags);
- how the source model initialises or regularises target models;
- target adaptation schedules;
- few-shot adaptation;
- how slide embeddings are formed.

Models must consume bags of patch features and predict from slide-level
labels within the per-module budget.

## Out of Bounds
- Adding training data or external models.
- Supervised patch-level labels, which do not exist.
- Hand-tuning to the public dev tasks or public probes, which are not the
  hidden ones.
- Making a module depend on anything but the bag it is given.
