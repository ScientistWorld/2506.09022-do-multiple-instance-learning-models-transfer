#!/usr/bin/env python3
"""Deterministic bag-feature benchmark for supervised MIL transfer.

The real paper uses pre-extracted UNI patch embeddings from whole-slide
pathology images. This generator creates fixed patch-feature bags with the
same computational interface: each slide is a variable-size bag of patch
embeddings and one slide-level label. Sparse diagnostic instances are shared
between the source and target tasks so supervised source pretraining can learn
an aggregation strategy that transfers to a low-data target task.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _orthonormal(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    return q[:n].astype(np.float32)


def _make_bag(
    rng: np.random.Generator,
    label: int,
    prototypes: np.ndarray,
    backgrounds: np.ndarray,
    feature_dim: int,
    min_patches: int,
    max_patches: int,
    diagnostic_strength: float,
    nuisance_strength: float,
    diagnostic_fraction: float,
    source: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n_patches = int(rng.integers(min_patches, max_patches + 1))
    bg_ids = rng.integers(0, len(backgrounds), size=n_patches)
    patches = nuisance_strength * backgrounds[bg_ids]
    patches += rng.normal(scale=1.05, size=(n_patches, feature_dim)).astype(np.float32)

    n_diag = max(1, int(round(n_patches * diagnostic_fraction)))
    diag_idx = rng.choice(n_patches, size=n_diag, replace=False)
    if source:
        proto_ids = np.full(n_diag, label, dtype=np.int64)
    else:
        pool = np.arange(0, 6) if label == 0 else np.arange(6, 12)
        proto_ids = rng.choice(pool, size=n_diag, replace=True)
    patches[diag_idx] += diagnostic_strength * prototypes[proto_ids]

    # Mild bag-level nuisance correlations make the target non-trivial without
    # creating a shortcut that ignores sparse diagnostic patches.
    patches += rng.normal(scale=0.25, size=(1, feature_dim)).astype(np.float32)
    return patches.astype(np.float32), diag_idx.astype(np.int64)


def _split_indices(labels: np.ndarray, rng: np.random.Generator, train: float, val: float) -> dict[str, np.ndarray]:
    out = {"train": [], "val": [], "test": []}
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n_train = max(1, int(round(len(idx) * train)))
        n_val = max(1, int(round(len(idx) * val)))
        out["train"].extend(idx[:n_train])
        out["val"].extend(idx[n_train:n_train + n_val])
        out["test"].extend(idx[n_train + n_val:])
    return {k: np.array(sorted(v), dtype=np.int64) for k, v in out.items()}


def build_dataset(seed: int = 7) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    feature_dim = 64
    subtype_basis = _orthonormal(rng, 16, feature_dim)[:12]
    group_basis = _orthonormal(rng, 4, feature_dim)[:2]
    prototypes = []
    for cls in range(12):
        group = 0 if cls < 6 else 1
        proto = 1.35 * group_basis[group] + 0.85 * subtype_basis[cls]
        proto = proto / np.linalg.norm(proto)
        prototypes.append(proto.astype(np.float32))
    prototypes = np.stack(prototypes, axis=0)
    backgrounds = _orthonormal(rng, 24, feature_dim)

    specs = {
        "source": {
            "n": 840,
            "classes": 12,
            "train": 0.7,
            "val": 0.15,
            "diag_frac": 0.08,
            "diag_strength": 4.0,
            "nuisance_strength": 1.9,
        },
        "target": {
            "n": 220,
            "classes": 2,
            "train": 0.22,
            "val": 0.18,
            "diag_frac": 0.055,
            "diag_strength": 4.0,
            "nuisance_strength": 1.9,
        },
        # A separate frozen-feature target keeps the core fine-tuning result
        # intact while making KNN transfer less saturated than the main target.
        "knn_target": {
            "n": 260,
            "classes": 2,
            "train": 0.30,
            "val": 0.10,
            "diag_frac": 0.035,
            "diag_strength": 2.35,
            "nuisance_strength": 2.45,
        },
    }
    bags: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    diag_indices: dict[str, np.ndarray] = {}
    splits: dict[str, dict[str, np.ndarray]] = {}

    for task, spec in specs.items():
        task_bags = []
        task_diag = []
        task_labels = np.arange(spec["n"], dtype=np.int64) % spec["classes"]
        rng.shuffle(task_labels)
        for y in task_labels:
            bag, diag = _make_bag(
                rng,
                int(y),
                prototypes,
                backgrounds,
                feature_dim,
                min_patches=48,
                max_patches=96,
                diagnostic_strength=float(spec["diag_strength"]),
                nuisance_strength=float(spec["nuisance_strength"]),
                diagnostic_fraction=float(spec["diag_frac"]),
                source=(task == "source"),
            )
            task_bags.append(bag)
            task_diag.append(diag)
        bags[task] = np.array(task_bags, dtype=object)
        labels[task] = task_labels
        diag_indices[task] = np.array(task_diag, dtype=object)
        splits[task] = _split_indices(task_labels, rng, float(spec["train"]), float(spec["val"]))

    return {
        "bags": bags,
        "labels": labels,
        "diag_indices": diag_indices,
        "splits": splits,
        "feature_dim": feature_dim,
        "source_classes": specs["source"]["classes"],
        "target_classes": specs["target"]["classes"],
        "seed": seed,
    }


def save_dataset(path: Path, seed: int = 7) -> None:
    data = build_dataset(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        source_bags=data["bags"]["source"],
        target_bags=data["bags"]["target"],
        knn_target_bags=data["bags"]["knn_target"],
        source_labels=data["labels"]["source"],
        target_labels=data["labels"]["target"],
        knn_target_labels=data["labels"]["knn_target"],
        source_diag_indices=data["diag_indices"]["source"],
        target_diag_indices=data["diag_indices"]["target"],
        knn_target_diag_indices=data["diag_indices"]["knn_target"],
        source_train=data["splits"]["source"]["train"],
        source_val=data["splits"]["source"]["val"],
        source_test=data["splits"]["source"]["test"],
        target_train=data["splits"]["target"]["train"],
        target_val=data["splits"]["target"]["val"],
        target_test=data["splits"]["target"]["test"],
        knn_target_train=data["splits"]["knn_target"]["train"],
        knn_target_val=data["splits"]["knn_target"]["val"],
        knn_target_test=data["splits"]["knn_target"]["test"],
        feature_dim=np.array(data["feature_dim"], dtype=np.int64),
        source_classes=np.array(data["source_classes"], dtype=np.int64),
        target_classes=np.array(data["target_classes"], dtype=np.int64),
        seed=np.array(seed, dtype=np.int64),
    )


def load_dataset(path: str | Path) -> dict[str, object]:
    raw = np.load(path, allow_pickle=True)
    out = {
        "source": {
            "bags": raw["source_bags"],
            "labels": raw["source_labels"].astype(np.int64),
            "splits": {k: raw[f"source_{k}"].astype(np.int64) for k in ("train", "val", "test")},
        },
        "target": {
            "bags": raw["target_bags"],
            "labels": raw["target_labels"].astype(np.int64),
            "splits": {k: raw[f"target_{k}"].astype(np.int64) for k in ("train", "val", "test")},
        },
        "feature_dim": int(raw["feature_dim"]),
        "source_classes": int(raw["source_classes"]),
        "target_classes": int(raw["target_classes"]),
        "seed": int(raw["seed"]),
    }
    if "knn_target_bags" in raw:
        out["knn_target"] = {
            "bags": raw["knn_target_bags"],
            "labels": raw["knn_target_labels"].astype(np.int64),
            "splits": {k: raw[f"knn_target_{k}"].astype(np.int64) for k in ("train", "val", "test")},
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/downloads/synthetic_mil/synthetic_mil.npz")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    save_dataset(Path(args.output), seed=args.seed)


if __name__ == "__main__":
    main()
