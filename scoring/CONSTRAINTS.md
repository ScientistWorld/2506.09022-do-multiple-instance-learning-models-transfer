# Scientist Constraints

## Model
Submit TorchScript modules that map one bag of patch features
(`float32 [N, 64]`) to class logits (one module per target task) or to a
slide embedding (one module, at most 4096 values). Each module may store at
most 1.0M tensor elements (parameters plus buffers) and at most 4.5 MB of
archive. Larger modules fail the run. Modules run on CPU, one bag at a
time. They must be deterministic and must not depend on other bags.

## Data
Use only `data/synthetic_mil_v2/`. Do not add external slides, features or
generated training examples.

- Each task's model may be trained on the source task and on any labelled
  training or validation slides in the data.
- The dev slides of `train_eval` tasks and the public probes are for
  measuring progress. Training on them only inflates `scores_train.json`.
- Unlabelled use of public bags is allowed.

## Frozen embeddings
`embedder.pt` is judged on probe tasks it has never seen. It is one model
shared by all probes and must not be adapted per probe.

## Evaluation
Do not modify `eval/`, `scripts/evaluate_*.sh` or `data/synthetic_mil_v2/`.
Report every experiment in `scoring/TARGETS.md` by providing a module for
every task in the manifest. A missing module fails the whole run.

## Compliance Checklist
- [ ] Uses only the provided source and target data
- [ ] One logits module per fine-tuning and few-shot task, one embedder
- [ ] Every module within the 1.0M-element / 4.5 MB budget
- [ ] No evaluator, data or scoring file modified
