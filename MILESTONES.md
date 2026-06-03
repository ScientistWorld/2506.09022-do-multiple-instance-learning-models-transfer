# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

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

### [2026-06-03 03:46] - core_claim
- Audited the implementation and confirmed it is a recognizable ABMIL
  supervised transfer reproduction, with method-independent evaluation.
- Found that the updated KNN target was documented but not yet backed by a
  fresh `scores.json`, and that reused output directories could allow stale
  artifacts into all-experiment scoring.
- Fixed `scripts/method.sh` to clear the configured output directory before
  rerunning the method. Current milestone remains `core_claim` until the new
  job validates both experiments.

### [2026-06-03 03:27] - core_claim
- Continued from an existing `core_claim` reproduction of ABMIL supervised
  MIL transfer.
- Added a separate frozen-feature target for KNN transfer evaluation so the
  next job can test an additional paper evaluation mode without saturating the
  fine-tuning target.
- Kept the current milestone at `core_claim` pending compute-job results.

## Stop Justification
- Stopping at `secondary_claims`: the packaged environment now reproduces the
  core ABMIL supervised MIL transfer claim and two secondary paper claims on a
  compact synthetic MIL benchmark. Higher milestones would require implementing
  more of the paper's large architecture/task matrix rather than fixing a
  current blocker.
