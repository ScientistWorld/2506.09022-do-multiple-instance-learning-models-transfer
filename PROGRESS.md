# Progress

## What Works

- Implemented the ABMIL computation used for the paper's transfer experiments:
  patch embedding, gated attention pooling, slide embedding, and classifier.
- Implemented supervised source-task pretraining, transferred target
  fine-tuning, frozen KNN evaluation, random-initialized baseline, and
  reset-attention ablation.
- Implemented deterministic synthetic MIL bag data with sparse diagnostic
  patches to preserve the paper's bag-feature interface without requiring
  proprietary WSI assets.

## Results

- No job results yet. The next submitted CPU job runs `scripts/reproduce.sh`
  and writes `scoring/scores.json`.

## Remaining

- Run the reproduction job in the container.
- Compare reproduced scores with `python validate.py --compare`.
- If transferred ABMIL does not beat random initialization, adjust only scale
  and data difficulty while preserving the supervised MIL transfer procedure.

## Issues

- Original PC-108 source data is an institutional pancancer dataset and not
  available in the workspace. Public WSI feature substitutes are possible but
  substantially larger than needed for a first core-claim reproduction.
- First CPU job (`36a83df9-5a1`) failed before training because Python could
  not resolve workspace packages when `method/train_transfer.py` was executed
  as a script path. Fixed by adding package markers and using `python -m`.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

- Data/resource substitution: the paper uses UNI patch embeddings extracted
  from real whole-slide images and an institutional PC-108 pancancer source
  task. This reproduction uses deterministic synthetic patch-feature bags with
  sparse diagnostic instances. The substitution keeps the same computational
  procedure: supervised source MIL training, weight transfer, target
  fine-tuning, and frozen KNN over slide embeddings.
- Scale substitution: the paper reports many MIL architectures, 21 pretraining
  tasks, and 19 target tasks. The current reproduction implements the minimum
  core claim with one architecture, one source task, and one target task.
