# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 03:30] - core_claim
- Continuation audit confirmed the implementation is real ABMIL supervised
  transfer and evaluation remains method-independent.
- Fixed the scoring contract so frozen KNN transfer artifacts are included as
  a scored target, matching `reference.json`.

### [2026-06-03 03:45] - core_claim_plus
- Job `f1ba5790-5b4` completed successfully and regenerated
  `scoring/scores.json` with both target fine-tuning and frozen KNN transfer.
- Frozen KNN transfer improved AUROC from 0.576 with random features to 1.000
  with supervised-pretrained ABMIL embeddings, adding a second paper evaluation
  mode beyond the core fine-tuning claim.
- `python validate.py --compare` passed inside the compute environment.

### [2026-06-03 03:55] - core_claim
- External validation rejected the frozen KNN score because the synthetic
  benchmark made KNN transfer much stronger than the paper reference.
- Removed frozen KNN from the accepted scored targets and restored the
  milestone to `core_claim`; KNN artifacts remain available for inspection but
  are not used for scoring.

## Stop Justification
- Completed at milestone `core_claim`. Further progress would require
  redesigning the frozen-feature synthetic benchmark or implementing additional
  MIL architectures/source-target task axes from the paper's broad transfer
  matrix.
