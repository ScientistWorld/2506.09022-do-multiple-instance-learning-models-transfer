# Experiment Overview

## synthetic_abmil_transfer
Tests whether a slide-level bag classifier benefits from supervised source-task
pretraining when it is adapted to a separate low-data target task. The
experiment compares predictive performance under the same data split, model
size, and evaluation metric.

## synthetic_abmil_knn
Tests whether frozen slide-level embeddings from the source-trained bag
classifier are more useful than embeddings from an untrained bag classifier.
The experiment uses the same target split and evaluates a lightweight nearest
neighbor classifier on held-out target bags.
