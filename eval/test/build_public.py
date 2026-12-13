#!/usr/bin/env python3
"""GYM-PRIVATE: write the public (agent-visible) data from the hidden world.

Run once by the gym maintainer; the output under data/synthetic_mil_v2/ is
committed. It contains source-task bags with labels, train/val bags with
labels for every fine-tuning task, the K-shot training bags of every few-shot
task, labelled dev bags for the "d" tasks only, and the labelled public probe
tasks. It contains no hidden-test bag, no hidden-test label, no patch label
and nothing about the generator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from eval.test import world as W


def _pack(prefix: str, bags: list[np.ndarray], labels: np.ndarray, splits: np.ndarray) -> dict[str, np.ndarray]:
    offsets = np.zeros(len(bags) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(b) for b in bags])
    return {
        f"{prefix}__features": np.concatenate(bags, axis=0).astype(np.float16),
        f"{prefix}__offsets": offsets,
        f"{prefix}__labels": labels.astype(np.int64),
        f"{prefix}__split": splits.astype(np.int64),
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(out_dir: Path, config: str | None = None) -> None:
    world = W.World(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "format": "synthetic_mil_v2",
        "feature_dim": W.FEATURE_DIM,
        "split_codes": {"train": 0, "val": 1, "dev": 2},
        "probe_split_codes": {"knn_train": 0, "knn_test": 1},
        "source": {},
        "finetune": {},
        "fewshot": {},
        "probes": {},
        "files": {},
    }

    bags, labels, splits = world.sample_source()
    arrays = _pack("source", bags, labels, splits)
    np.savez_compressed(out_dir / "source.npz", **arrays)
    manifest["source"] = {
        "n_classes": W.N_SOURCE_ORGANS * W.TYPES_PER_ORGAN,
        "n_bags": len(bags),
        "split_sizes": {k: int((splits == W.SPLIT_CODES[k]).sum()) for k in W.SOURCE_PER_CLASS},
    }

    for group_name, hidden, dev, per_class_spec in (
        ("finetune", W.FINETUNE_HIDDEN, W.FINETUNE_DEV, W.FINETUNE_PER_CLASS),
        ("fewshot", W.FEWSHOT_HIDDEN, W.FEWSHOT_DEV, W.FEWSHOT_PER_CLASS),
    ):
        arrays = {}
        for scored_by, tasks in (("hidden_test", hidden), ("train_eval", dev)):
            for name, kind in tasks:
                spec = world.task(name, kind)
                all_bags: list[np.ndarray] = []
                all_labels: list[np.ndarray] = []
                all_splits: list[np.ndarray] = []
                for split, per_class in per_class_spec.items():
                    if split == "dev" and scored_by != "train_eval":
                        continue  # hidden-scored tasks expose no held-out labels
                    b, y = world.sample_split(spec, per_class, W.STREAM_PUBLIC, split)
                    all_bags.extend(b)
                    all_labels.append(y)
                    all_splits.append(np.full(len(y), W.SPLIT_CODES[split], dtype=np.int64))
                lab = np.concatenate(all_labels)
                spl = np.concatenate(all_splits)
                arrays.update(_pack(name, all_bags, lab, spl))
                manifest[group_name][name] = {
                    "n_classes": spec["n_classes"],
                    "scored_by": scored_by,
                    "split_sizes": {
                        k: int((spl == W.SPLIT_CODES[k]).sum())
                        for k in per_class_spec
                        if int((spl == W.SPLIT_CODES[k]).sum()) > 0
                    },
                }
        np.savez_compressed(out_dir / f"{group_name}.npz", **arrays)

    arrays = {}
    for name, kind in W.PROBE_DEV:
        spec = world.task(name, kind)
        tr_b, tr_y = world.sample_split(spec, W.PROBE_DEV_PER_CLASS["knn_train"], W.STREAM_PUBLIC, "knn_train")
        te_b, te_y = world.sample_split(spec, W.PROBE_DEV_PER_CLASS["knn_test"], W.STREAM_PUBLIC, "knn_test")
        lab = np.concatenate([tr_y, te_y])
        spl = np.concatenate([np.zeros(len(tr_y), dtype=np.int64), np.ones(len(te_y), dtype=np.int64)])
        arrays.update(_pack(name, tr_b + te_b, lab, spl))
        manifest["probes"][name] = {
            "n_classes": spec["n_classes"],
            "scored_by": "train_eval",
            "split_sizes": {"knn_train": len(tr_y), "knn_test": len(te_y)},
        }
    np.savez_compressed(out_dir / "probes.npz", **arrays)
    manifest["hidden_probe_count"] = len(W.PROBE_HIDDEN)

    for fname in ("source.npz", "finetune.npz", "fewshot.npz", "probes.npz"):
        manifest["files"][fname] = {"sha256": _sha256(out_dir / fname), "bytes": (out_dir / fname).stat().st_size}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: manifest[k] for k in ("files", "source")}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic_mil_v2")
    p.add_argument("--config", default=None, help="world difficulty config (maintenance/calibration only)")
    args = p.parse_args()
    build(Path(args.out), args.config)


if __name__ == "__main__":
    main()
