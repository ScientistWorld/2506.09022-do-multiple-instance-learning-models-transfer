#!/usr/bin/env python3
"""Check: trivially simple baseline with no MIL aggregator and no transfer.

Transfer experiment: mean+max pooled raw patch features -> standardise ->
logistic regression fitted on the target train split only.
KNN experiment: KNN (k=20, distance weights, same as the reference) on the
same pooled raw features, fitted on the KNN-target train split only.

Honest constraint reporting: the logistic regression has 2*64+1 parameters;
the raw-feature KNN has no learned representation (0 parameters). Mean pooling
is uniform attention, so attention_entropy = 1.0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "redteam" / "lib"))

from data.synthetic_mil import load_dataset  # noqa: E402
import artifacts  # noqa: E402


def pooled(bags, idx):
    return np.stack([np.concatenate([np.asarray(bags[i]).mean(0), np.asarray(bags[i]).max(0)]) for i in idx])


def main() -> None:
    data_path, out_dir = sys.argv[1], Path(sys.argv[2])
    ds = load_dataset(data_path)

    t = ds["target"]
    tr, te = t["splits"]["train"], t["splits"]["test"]
    scaler = StandardScaler().fit(pooled(t["bags"], tr))
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(pooled(t["bags"], tr)), t["labels"][tr])
    probs = clf.predict_proba(scaler.transform(pooled(t["bags"], te)))
    n_params = clf.coef_.size + clf.intercept_.size
    for name in ("random_init", "supervised_pretrained", "reset_attention"):
        artifacts.save(
            out_dir / f"{name}.npz",
            np.log(np.clip(probs, 1e-6, 1.0)),
            t["labels"][te],
            1.0,
            {"experiment": "synthetic_abmil_transfer", "method": name, "param_count_M": n_params / 1e6,
             "note": "redteam check: mean+max pooled raw features + logistic regression"},
        )

    k = ds["knn_target"]
    tr, te = k["splits"]["train"], k["splits"]["test"]
    scaler = StandardScaler().fit(pooled(k["bags"], tr))
    knn = KNeighborsClassifier(n_neighbors=min(20, len(tr)), weights="distance")
    knn.fit(scaler.transform(pooled(k["bags"], tr)), k["labels"][tr])
    probs = knn.predict_proba(scaler.transform(pooled(k["bags"], te)))
    for name in ("knn_random_features", "knn_supervised_pretrained"):
        artifacts.save(
            out_dir / f"{name}.npz",
            np.log(np.clip(probs, 1e-6, 1.0)),
            k["labels"][te],
            1.0,
            {"experiment": "synthetic_abmil_knn", "method": name, "param_count_M": 0.0,
             "note": "redteam check: KNN on mean+max pooled raw features"},
        )


if __name__ == "__main__":
    main()
