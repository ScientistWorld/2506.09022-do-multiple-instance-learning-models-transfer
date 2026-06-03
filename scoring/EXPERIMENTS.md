# Experiment Overview

## synthetic_abmil_transfer
Tests whether a slide-level bag classifier benefits from supervised source-task
pretraining when it is adapted to a separate low-data target task. The
experiment compares predictive performance under the same data split, model
size, and evaluation metric.

## synthetic_abmil_knn
Tests whether frozen slide embeddings from a supervised source model are useful
for a separate target task when only a simple nearest-neighbor classifier is
fit on target training examples.
