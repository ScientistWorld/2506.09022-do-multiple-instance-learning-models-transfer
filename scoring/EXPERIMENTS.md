# Experiment Overview

## finetune_transfer (weight 0.5)
Can knowledge from a large labelled source task make slide classifiers
better on new, low-data target tasks? Each target task has 40 labelled
training slides per class. The score is held-out discrimination averaged over
eight hidden target tasks: some in organs present in the source task, some
not, some subtype and some subtle biomarker tasks. The worst task is also
scored, so a gain must hold up across tasks. The fixed `random_init` row
shows how the same model class does without any source knowledge.

## frozen_knn_transfer (weight 0.3)
Are slide representations useful for tasks they were never trained on? A
single embedding model is applied unchanged to eight hidden probe tasks
whose labels the submission never sees. A k-nearest-neighbour classifier,
fitted by the evaluator on embedded probe slides, measures how well the
embedding separates each task's classes. The fixed
`knn_random_features` row is the untrained reference point.

## fewshot_transfer (weight 0.2)
How far does source knowledge go when a target task has only four labelled
slides per class and no validation data? The score is held-out
discrimination averaged over eight hidden few-shot tasks. This is the regime
where models trained without source knowledge are weakest, and where the
reference study leaves the most room.
