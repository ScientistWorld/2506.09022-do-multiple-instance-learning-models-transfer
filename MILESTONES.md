# Reproduction Milestones

**Current: core_claim**

## Progress Log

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
- Not stopping; submitting another job to validate the added frozen-feature
  transfer setting.
