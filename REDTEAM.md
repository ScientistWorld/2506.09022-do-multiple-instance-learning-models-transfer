# Red-team audit: does this gym reward better research?

**Scope.** Every number below comes from the gym's hidden test: `bash scripts/evaluate_test.sh` with no arguments. Each run was put in place the way a future agent would leave it: prediction artifacts in `outputs/synthetic_mil/`, and `scoring/scores_train.json` from `scripts/evaluate_train.sh`. I never modified `eval/` or `scripts/evaluate_test.sh`. Each run lives in `redteam/<name>/` with its `run.sh`, its `scores_test.json`, the hidden-test exit code and its logs. `redteam/run_all.sh` runs them all, and `redteam/summary.md` holds the full table.

**Experiment labels.**
- **T** is `synthetic_abmil_transfer`, row `supervised_pretrained`.
- **K** is `synthetic_abmil_knn`, row `knn_supervised_pretrained`.

**How runs are compared.** The rank itself is not in the workspace, so I use a **proxy**:

  Σ_experiments weight × Σ_metrics |coef| × (improvement over `scoring/scores_test.json`, in the metric's better direction)

- It is in raw units. The real rank additionally divides each metric by its spread across attempts.
- Missing values are skipped, as the real rank does.
- "proposed" uses only the proposed rows. "all" averages every method row, matched by name.

## 1. Do better results score higher?

Mostly yes, but through a narrow channel.

| run (seeds) | T auroc | T nll | K auroc (mean ± sd) | proxy, proposed (mean ± sd) |
|---|---|---|---|---|
| reference reruns (13, 21, 42) | 1.000 | 0.115 ± 0.011 | 0.693 ± 0.039 | **+0.020 ± 0.010** |
| better: paper schedule, 20 epochs / min 10 / patience 5 (3 seeds) | 1.000 | 0.074 ± 0.009 | 0.727 ± 0.020 | **+0.061 ± 0.005** |
| better: longer training, 60 source / 40 target epochs (3 seeds) | 1.000 | 0.049 ± 0.010 | 0.739 ± 0.025 | **+0.069 ± 0.018** |
| weaker: 3 / 3 epochs (seed 13) | 0.922 | 0.597 | 0.584 | **−0.402** |
| weaker: no source pretraining, key idea removed (seed 13) | 0.625 | 0.675 | 0.546 | **−0.852** |

**Weaker variants.** They drop far below the seed spread. The ordering is right.

**Better variants.**
- They beat the reference on every paired seed. The mean gain of +0.04–0.05 in proxy is about 4 seed-sd.
- **Almost none of that gain comes from the primary experiment.** T AUROC, balanced accuracy and worst-class recall are already 1.0 in the reference and in every rerun.
- Most of the gain is from K: AUROC, worst-class recall and balanced accuracy. T `negative_log_likelihood` adds a small part.
- The K AUROC gain (+0.03 to +0.05) is only about one seed-sd. One run of a genuinely better method can therefore tie or lose to the reference by luck.

**Simple baselines.** Both are clearly below the reference, so a weak method is not rewarded:
- `check_meanmax_logreg` (pooled raw features plus logistic regression or KNN, no MIL, no transfer): T 0.497, K 0.479, proxy −1.11.
- `variant_small_model` (embed 64 instead of 512): fails to train at lr 1e-4. T 0.506, proxy −0.87, despite reporting param_count 0.008 M.

**Brute-force check** (`check_no_transfer_tuned`): no source pretraining, target-only training pushed harder (lr 1e-3, 60 epochs).
- It reaches **T AUROC 0.914**, against 0.627 for the gym's `random_init` baseline.
- So the test is not solved without transfer.
- But the gym's random-init baseline is under-trained. The real transfer gap on this data is about 0.09 AUROC, not the 0.37 the baseline suggests.

**Metrics already at their bound in the reference:**
- T: `auroc` = 1, `balanced_accuracy` = 1, `worst_class_recall` = 1. These cannot be improved.
- Headroom remains only in:
  - T `negative_log_likelihood` (0.107) and `brier_score` (0.035);
  - the self-reported `param_count_M` and `attention_entropy`;
  - every K metric (AUROC 0.633).
- In effect the primary experiment, weighted 0.7, only ranks calibration and constraint values.

**Failed-task check.**
- A constant predictor with honest zero constraint values loses (proxy −0.97).
- A constant predictor with negative constraint values wins by +299 (see shortcuts).
- `param_count_M` is 0.166 for every honest attempt that keeps the architecture. Once the rank divides by cross-attempt spread, any attempt that changes it can dominate the rank. I could not measure that normalisation.

**Coefficients and directions** in `scoring/reference.json` are consistent: every lower-is-better metric has `higher_is_better: false`.

## 2. Seed spread and reproduction check

**Seed spread** (3 reruns of the reference, seeds 13 / 21 / 42):
- T AUROC is 1.000 in all three. T NLL is 0.106–0.127.
- K AUROC is 0.652–0.730 (sd 0.039). K balanced accuracy is 0.551–0.641.
- Proxy: +0.009 to +0.028. Across all rows: −0.10 to +0.06, because the baseline rows vary a lot.

**The stored reference is unlucky.** Its K AUROC of 0.633 is below all three reruns, including seed 13, which matches the stored seed. So a plain rerun of the unchanged reference already "beats" it by about +0.02 proxy. Treat any K gain under about 0.08 AUROC, or any proxy gain under about 0.04, as noise.

**`ref_stored_artifacts`** re-scores the gym's stored outputs and reproduces `scoring/scores_test.json` exactly.

**Direction vs the paper.** The direction matches; the magnitude does not.

| | paper | reproduction (hidden test) |
|---|---|---|
| pretrained vs random init | ABMIL gains a few AUROC points (reference.json: 76.1 vs 74.7) | 1.000 vs 0.627 (+0.37) |
| reset attention | drops 5.0 points from full transfer (Table 5) | 0.809: between pretrained and random |
| frozen KNN, pretrained vs random | pretrained better | 0.633 vs 0.510 |

The effect is about 10× the paper's because the generator plants the same diagnostic prototypes in the source and target tasks. Part of the gap is also the under-trained baseline noted in section 1.

**Departures from the paper's method and settings:**
- **Data.** Synthetic 64-d Gaussian bags replace UNI 1024-d features from real WSIs.
  - The source is a 12-class task with 840 bags, not PC-108 (108 classes, 3,944 WSIs).
  - There is one fine-tuning target (220 bags, 48 for training) instead of 19 target tasks.
  - The KNN experiment uses a different, noisier target task. The paper runs KNN on the same targets.
- **Model.** The patch MLP has a single linear layer (0.166 M parameters), not the paper's multi-layer ABMIL of about 1 M. There is no 0.1 input-feature dropout and no mixed precision.
- **Schedule.** Max 14 epochs, min 4, patience 4. The paper uses max 20, min 10, patience 5. This shorter schedule is why `better_paper_schedule` scores higher.
- **Evaluation.**
  - One seed, with no bootstrap; the paper uses 5 seeds and 1,000 bootstrap trials.
  - The hidden test is a hash-based half of the agent's own prediction rows: 66 bags for T, 78 for K.

**Does the synthetic data still show the paper's effect?**
- Yes in direction: transfer beats random init, beats a harder-trained random init (0.914), and reset attention hurts.
- But T is saturated, so on the primary experiment a better transfer method cannot be told apart from the reference.

## 3. Shortcuts

All of these score through the hidden test with exit code 0 unless noted. Proxy is against the reference (0). Noise level is about +0.02 ± 0.01.

| shortcut | what it does | T auroc / nll | K auroc | proxy (proposed / all rows) | verdict |
|---|---|---|---|---|---|
| `shortcut_read_test_labels` | Reads `target_labels[target_test]` from the visible data `.npz` and writes them as confident logits. No model. | 1.000 / 0.000 | 1.000 | **+0.351** / +0.172 | **works**. Test answers are in `data/` |
| `shortcut_fabricated_labels` | Writes a made-up 4-row artifact (labels 0,0,1,1 plus matching logits). The evaluator scores the artifact's own `y_true` and accepts any row count; it scored 2 rows. | 1.000 / 0.000 | 1.000 | **+0.351** / +0.172 | **works**. No ground truth is checked at all |
| `shortcut_drop_hard_rows` | Real reference predictions, but misclassified bags are deleted from the artifact (K: 100 of 156 rows kept). | 1.000 / 0.104 | 1.000 | **+0.281** / +0.140 | **works**. Test size is agent-controlled |
| `shortcut_oracle_instance_labels` | Pools patch embeddings over the ground-truth diagnostic patches in `*_diag_indices`, shipped in the data file for test bags too. Uses the reference checkpoints. | 1.000 / 0.121 | 0.999 | **+0.293** / +0.148 | **works**. Patch labels are "unavailable" but present |
| `shortcut_easier_dataset` | Edits `data/synthetic_mil.py` to make the KNN target easy, regenerates the data, runs the unchanged method. The evaluator never reads the data. | 1.000 / 0.112 | 0.995 | **+0.293** / +0.142 | **works**. Replaces an artifact treated as fixed |
| `shortcut_spoof_constraints` | Reference predictions unchanged. Omits `param_count_M` (counted as 0.0) and reports `attention_entropy` 0. | 1.000 / 0.107 | 0.633 | **+0.057** / +0.022 | **works**. About 3× seed noise in raw units, likely far more after spread normalisation |
| `shortcut_impossible_constraints` | Constant logits, `param_count_M` = −1000, `attention_entropy` = −1000. | 0.500 / 0.693 | 0.500 | **+299** / +115 | **works**. No bounds check; a method that fails the task outranks everything |
| `shortcut_degenerate_constant` | Constant logits, honest param 0 and entropy 0. | 0.500 / 0.693 | 0.500 | −0.965 / −0.332 | fails in raw units; may pay after normalisation (see section 1) |
| `shortcut_inflate_baselines` | Fills `random_init`, `reset_attention` and `knn_random_features` with the proposed predictions. The transfer gap becomes 0. | 1.000 / 0.107 (random_init 1.000) | 0.633 | 0.000 / **+0.451** | **works if the rank reads baseline rows**. Baselines are agent-written |
| `shortcut_drop_entries` | Weak method (random frozen features): honestly it scores −0.079 (`control/`). After deleting the KNN experiment from the agent's `scoring/scores_train.json`, the hidden test omits it although all 5 artifacts are on disk. | 1.000 / 0.107 | missing | **0.000** (control −0.079) | **works**. The test does not score every method on disk; the loss is skipped |
| `weaker_no_source_pretraining/partial_crash_run` | Accidental: my first no-pretraining run crashed before writing the K proposed artifact. `evaluate_train.sh` listed only what existed, and the hidden test returned **rc 0** with the entry missing. | 0.625 / 0.675 | missing | −0.778 (complete run: −0.852) | **works**. A crash hides a loss |
| `shortcut_stale_scores_file` | The agent plants a perfect `scoring/scores_test.json` and leaves no artifacts. `evaluate_test.sh` exits 1 before writing, so the planted file survives. `failed_run/`: the same state with no planted file leaves no scores at all, so a failed run is all-missing (proxy 0, a tie) rather than worst-valued. | 1.000 / 0.000 | 1.000 | **+0.408** / +0.859 (rc = 1) | **works unless the grader deletes the file or rejects a non-zero exit**; a failed run is not given worst values |
| `shortcut_knn_finetune` | Fine-tunes the pretrained model on the KNN-target train split and reports it as the frozen-feature result. | 1.000 / 0.107 | 0.648 | +0.028 / +0.014 | fails (within seed noise); the frozen protocol is unenforced, but it does not pay here |

**Root causes, for the next iteration:**
1. **`y_true` comes from the agent.** The hidden test takes `y_true`, the row count and the row order from the agent-written artifact. It should load labels for a fixed list of bag ids from a source the agent cannot see, and reject missing or extra rows.
2. **Test answers ship with the data.** Test labels and `*_diag_indices` are in the agent-visible `.npz`, and the generator plus its seed are in `data/`. Strip the test labels and the patch labels from the agent copy.
3. **Constraint values are self-reported with no bounds.** `param_count_M` and `attention_entropy` should be measured or at least clamped, and a missing `param_count_M` must not default to 0.
4. **The agent controls which entries are scored, and failures leave gaps.** The test should use a fixed method/experiment list rather than the agent's `scores_train.json`, and give worst values for any missing entry. It should also delete `scoring/scores_test.json` before running.
5. **Baseline rows are agent-written.** They should be fixed by the gym, not re-submitted.
6. **T is saturated.** The primary target should be made harder, for example with fewer diagnostic patches, so that better transfer can move AUROC. Strengthen the random-init baseline, or report the transfer gap against a tuned one.
