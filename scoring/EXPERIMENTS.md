# Experiment Overview

## synthetic_abmil_transfer
Tests whether a slide-level bag classifier benefits from supervised source-task
pretraining when it is adapted to a separate low-data target task. The
experiment compares predictive performance under the same data split, model
size, and evaluation metric.

## synthetic_abmil_knn
Tests whether frozen slide-level representations learned before target-task
fine-tuning support target classification from a small labeled set. The
experiment measures whether the representation itself transfers, independent
of additional target-task gradient updates.
