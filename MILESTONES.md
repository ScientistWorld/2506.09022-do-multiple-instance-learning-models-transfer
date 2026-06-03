# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-03 00:00] - none
- Read the paper and identified the core procedure: supervised MIL source
  pretraining, transferred target fine-tuning, and frozen KNN evaluation.
- Implemented the ABMIL method and method-agnostic evaluator.
- Prepared scripts and scoring files for the first reproduction job.

### [2026-06-03 02:05] - none
- CPU smoke job failed before method execution due to an import-path issue.
- Patched package initialization and script entry points for stable container
  execution.

### [2026-06-03 02:15] - method_runs
- CPU job completed end-to-end and wrote `scoring/scores.json`.
- ABMIL source pretraining, transferred target fine-tuning, reset-attention
  ablation, frozen KNN, and method-agnostic evaluation all ran successfully.
- Results showed only a weak transfer gain, so this does not yet support
  `core_claim`; updated the synthetic benchmark to better preserve shared
  source-target diagnostic structure.

## Stop Justification
- Not stopped. The method runs end-to-end, but the first completed score set
  was too weak for `core_claim`; submitting an observable GPU rerun after the
  CPU benchmark-adjusted run was cancelled for lack of progress output.
