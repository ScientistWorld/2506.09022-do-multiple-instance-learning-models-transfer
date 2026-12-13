# Evaluation Protocol

Evaluation runs submitted models; it never imports or reruns solution code.

## Submission format

A submission is a directory `outputs/<name>/` holding TorchScript modules
(`torch.jit.save` of a traced or scripted module):

| file | input | output |
|---|---|---|
| `finetune/<task>.pt` for every task in `finetune.npz` | one bag, float32 tensor `[N, 64]` | class logits `[C]` |
| `fewshot/<task>.pt` for every task in `fewshot.npz` | one bag, float32 tensor `[N, 64]` | class logits `[C]` |
| `embedder.pt` | one bag, float32 tensor `[N, 64]` | slide embedding `[E]`, `1 <= E <= 4096` |

The evaluators run on CPU, one bag at a time. The ranked submission is
`outputs/supervised_pretrained/` (written by `scripts/method.sh`). Any other
directory in `outputs/` is scored too, under its own name, so variants can be
compared side by side. Directories whose names start with `_` are ignored.

## Scoring

`scripts/evaluate_train.sh` writes `scoring/scores_train.json` from the public
`train_eval` tasks. The hidden test writes `scoring/scores_test.json` with the
same code path on held-out data. Both take no arguments and score every
submission on disk. Every number is computed by the evaluator from the
modules' outputs and the evaluator's own labels.

| experiment | what is scored | metrics |
|---|---|---|
| `finetune_transfer` | each fine-tuning task's module on held-out slides of that task | mean AUROC (macro one-vs-rest for 3 classes), mean balanced accuracy, worst-task AUROC |
| `frozen_knn_transfer` | `embedder.pt` on probe tasks whose labels the submission never sees; the evaluator fits its own k-NN (k = 20, distance-weighted, Euclidean) on 125 embedded slides per class and scores the queries | mean AUROC, mean balanced accuracy, worst-probe AUROC |
| `fewshot_transfer` | each few-shot task's module on held-out slides of that task | mean AUROC, mean balanced accuracy |

Balanced accuracy uses the argmax of the logits. The hidden test uses:

- 8 fine-tuning tasks with 300 held-out slides per class (200 for the
  3-class task);
- 8 probe tasks with 125 queries per class;
- 32 few-shot tasks with 200 held-out slides per class.

## Fixed rows

The comparison rows `random_init` (same architecture without transfer),
`reset_attention` (a fixed ablation row from the reference study) and
`knn_random_features` (embeddings from a randomly initialised model) are
frozen inside the evaluators. A submission cannot change them. Directories in
`outputs/` with those names are ignored.

## Failure rule and model budget

Every module may store at most 1.0M tensor elements (parameters plus
buffers) and its archive may be at most 4.5 MB. The submission fails if any
module:

- is missing or cannot be loaded,
- exceeds either budget,
- raises an error, or returns the wrong number of values, values of varying
  size, or non-finite values.

A failed submission gets the worst value (0.0) in every metric of every
experiment. The row `supervised_pretrained` is always written, worst-valued
if that directory is absent.
