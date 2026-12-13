# Problem Definition

Whole-slide pathology models see a slide as a bag of patch-level feature
vectors and must predict one slide-level label. Patch labels are never
available, and the diagnostic patches are a small, variable fraction of each
bag. Clinical target tasks usually have very few labelled slides.

The question this benchmark asks: given a large labelled **source** task and
many small labelled **target** tasks, how well can slide-level models be made
to perform on the targets, and how general are the slide representations
learned without target labels?

## Data (`data/synthetic_mil_v2/`, loader `data/mil_data.py`)

The benchmark is a compact synthetic stand-in for pre-extracted pathology
patch features: every slide is a bag of 24-48 patch vectors of dimension 64,
stored as float16. It is committed to the repository (about 27 MB).

- **Source task** (`source.npz`): 24-class slide classification over six
  organs, 40 labelled training and 10 validation slides per class.
- **Fine-tuning target tasks** (`finetune.npz`, 14 tasks): binary or 3-class
  slide tasks with 40 labelled training and 16 validation slides per class.
  Some come from organs that occur in the source task, some from organs that
  do not; some ask for a subtype, some for a subtle biomarker-like property.
- **Few-shot target tasks** (`fewshot.npz`, 14 tasks): binary tasks of the
  same kinds with only 4 labelled training slides per class and no
  validation slides.
- **Probe tasks** (`probes.npz`): binary tasks used to judge slide
  embeddings without any training on them.

Each task in `manifest.json` is marked `scored_by`:

- `train_eval` tasks also ship labelled dev slides (and the public probes
  ship labelled neighbour and query slides); `scripts/evaluate_train.sh`
  scores them.
- `hidden_test` tasks ship only their training (and validation) slides. The
  hidden test scores them on held-out slides drawn from the same task, and
  scores frozen embeddings on 8 further probe tasks whose slides and labels
  are not public.

A solution therefore has to produce, for every task in the manifest, a model
that maps a bag of patch vectors to class logits, plus one slide-embedding
model. `briefing/evaluation.md` gives the submission format.
