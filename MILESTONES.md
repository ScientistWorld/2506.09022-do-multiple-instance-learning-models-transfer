# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-03 03:59] - secondary_claims
- Final verifier confirmed the claimed milestone is justified and no critical
  gym-readiness issues remain.
- Tightened method-agnostic documentation for from-scratch agents and reran
  `python validate.py --compare`; all checks passed.

### [2026-06-03 03:56] - secondary_claims
- Final audit confirmed the implementation uses the paper's actual ABMIL
  supervised MIL transfer computation at synthetic scale: source-task
  pretraining, transferred target fine-tuning, frozen KNN slide embeddings,
  and attention-reset ablation.
- `python validate.py --compare` passed with method/eval separation,
  artifact-reading evaluation, and train/test scoring checks.
- The current ceiling remains `secondary_claims` because the environment
  reproduces ABMIL transfer on a synthetic bag-feature benchmark, not the
  paper's full real-WSI matrix across 11 architectures and 21 pretraining
  tasks.

### [2026-06-03 03:32] - secondary_claims
- Reviewed completed GPU job `5d3d7070-394`; it exited successfully and ran
  `scripts/reproduce.sh` followed by `python validate.py --compare`.
- Fresh scoring now includes both accepted experiments:
  `synthetic_abmil_transfer` and `synthetic_abmil_knn`.
- Reproduced the main transfer effect: ABMIL fine-tuning improved from
  0.602 AUROC for `random_init` to 0.999 AUROC for
  `supervised_pretrained` at matched parameter count.
- Reproduced secondary evidence: resetting transferred attention reduced AUROC
  to 0.812, and frozen KNN improved from 0.554 AUROC with random features to
  0.717 AUROC with supervised pretrained features.
- Validation passed all scoring, method/eval separation, artifact-reading, and
  shared-path checks.

### [2026-06-03 03:27] - core_claim
- Continued from an existing `core_claim` reproduction of ABMIL supervised
  MIL transfer.
- Added a separate frozen-feature target for KNN transfer evaluation so the
  next job can test an additional paper evaluation mode without saturating the
  fine-tuning target.
- Kept the current milestone at `core_claim` pending compute-job results.

## Stop Justification
- Completed at milestone `secondary_claims`.
