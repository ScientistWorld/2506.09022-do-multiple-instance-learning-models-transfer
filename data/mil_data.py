#!/usr/bin/env python3
"""Loader for the public slide-bag benchmark in data/synthetic_mil_v2/.

Each slide is a bag (variable number of rows) of 64-d patch feature vectors
with one slide-level label. Files:

  source.npz    24-class labelled source task (split: 0 train, 1 val)
  finetune.npz  target tasks with train/val labels (split 0/1); tasks marked
                ``scored_by == "train_eval"`` also carry labelled dev bags
                (split 2) used by scripts/evaluate_train.sh
  fewshot.npz   target tasks with only 4 labelled training bags per class
                (split 0); "train_eval" tasks also carry dev bags (split 2)
  probes.npz    labelled probe tasks for frozen-embedding evaluation
                (split 0 = neighbour pool, 1 = queries); only the
                "train_eval" probes are public
  manifest.json task list, class counts, split sizes and file checksums

Tasks marked ``scored_by == "hidden_test"`` are scored on held-out bags that
are not part of this directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parent / "synthetic_mil_v2"
SPLIT_CODES = {"train": 0, "val": 1, "dev": 2}
PROBE_SPLIT_CODES = {"knn_train": 0, "knn_test": 1}


def _unpack(raw: np.lib.npyio.NpzFile, prefix: str) -> dict:
    feats = raw[f"{prefix}__features"]
    offsets = raw[f"{prefix}__offsets"]
    bags = [np.ascontiguousarray(feats[offsets[i]:offsets[i + 1]], dtype=np.float32) for i in range(len(offsets) - 1)]
    return {
        "bags": bags,
        "labels": raw[f"{prefix}__labels"].astype(np.int64),
        "split": raw[f"{prefix}__split"].astype(np.int64),
    }


def load_manifest(root: str | Path = DEFAULT_ROOT) -> dict:
    return json.loads((Path(root) / "manifest.json").read_text())


def load_public(root: str | Path = DEFAULT_ROOT, groups: tuple[str, ...] = ("source", "finetune", "fewshot", "probes")) -> dict:
    """Return {"feature_dim", "manifest", group: {...}} with float32 bags.

    source -> {"bags", "labels", "split", "n_classes"}
    finetune / fewshot / probes -> {task: {"bags", "labels", "split", "n_classes", "scored_by"}}
    """
    root = Path(root)
    manifest = load_manifest(root)
    out: dict = {"feature_dim": int(manifest["feature_dim"]), "manifest": manifest}
    if "source" in groups:
        with np.load(root / "source.npz", allow_pickle=False) as raw:
            src = _unpack(raw, "source")
        src["n_classes"] = int(manifest["source"]["n_classes"])
        out["source"] = src
    for group in ("finetune", "fewshot", "probes"):
        if group not in groups:
            continue
        tasks = {}
        with np.load(root / f"{group}.npz", allow_pickle=False) as raw:
            for name, info in sorted(manifest[group].items()):
                entry = _unpack(raw, name)
                entry["n_classes"] = int(info["n_classes"])
                entry["scored_by"] = info["scored_by"]
                tasks[name] = entry
        out[group] = tasks
    return out


def split_indices(entry: dict, split: str, probe: bool = False) -> np.ndarray:
    codes = PROBE_SPLIT_CODES if probe else SPLIT_CODES
    return np.flatnonzero(entry["split"] == codes[split])
