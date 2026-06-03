# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval.train.evaluate` and writes `scoring/scores_train.json`; the test script invokes `eval.test.evaluate`, writes `scoring/scores_test.json`, and uses the train score file only to require the same experiment/method entries.
- Checked for hardcoded method names. The split evaluators enumerate prediction artifacts from `outputs/synthetic_mil` or the caller-provided artifact directory; there is no fixed method default.
- Checked for train/test cross-import leakage with greps. The train and test evaluators duplicate the small metric helpers instead of importing across slices.
- Checked `reference.json` for forbidden paper-agreement metrics. The scoring entries measure prediction quality and constraints, not deviation from paper values.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n` on both split scripts, `py_compile` on both split evaluators, and `json.tool` on `scoring/reference.json`.

## Changed

- Added three train/test metrics computed from submitted logits and labels:
  - `worst_class_recall` to expose methods that raise AUROC while neglecting one class.
  - `negative_log_likelihood` to penalize overconfident wrong probabilities.
  - `brier_score` to add a calibration-sensitive probability metric independent of ranking.
- Updated `scoring/reference.json` so every nonzero metric has `higher_is_better`, `coefficient`, and `description`.
- Kept the existing deterministic stratified row split and artifact interface intact, so the held-out test slice remains a lightweight rescore of the same submitted prediction artifacts.

## Runtime Concerns For Next Iteration

- Local Python in this editing environment lacked NumPy when probed, so I did not execute the evaluators or inspect `.npz` contents at runtime. The runner/container should confirm the new metrics compute on real artifacts.
- `attention_entropy` and `param_count_M` are still artifact-reported values. They are useful constraints for honest methods but can be spoofed by a metric-gaming submission unless a later iteration requires richer artifacts or independent checkpoint inspection.
- The train/test split is a deterministic half-split of the already-produced target test predictions, not a new held-out data domain. The added calibration and worst-class metrics improve triangulation, but the next runner should watch for high train/test similarity if the underlying test set is too small or easy.
- The new probability metrics depend on logits being valid class scores with the same preprocessing in train and test. If future artifacts store already-normalized probabilities as logits, the softmax rescore will distort calibration.
