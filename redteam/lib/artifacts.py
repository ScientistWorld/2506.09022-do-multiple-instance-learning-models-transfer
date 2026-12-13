"""Read/write prediction artifacts in the format the gym's evaluator consumes.

Mirrors the artifact layout written by the reference method
(logits, y_true, attention_entropy, metadata JSON) so shortcuts can be put in
place exactly as a future agent would write them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load(path: str | Path) -> dict:
    raw = np.load(path, allow_pickle=True)
    return {
        "logits": raw["logits"].astype(np.float32),
        "y_true": raw["y_true"].astype(np.int64),
        "attention_entropy": float(raw["attention_entropy"]),
        "metadata": json.loads(str(raw["metadata"].item())),
    }


def save(path: str | Path, logits, y_true, attention_entropy: float, metadata: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        logits=np.asarray(logits, dtype=np.float32),
        y_true=np.asarray(y_true, dtype=np.int64),
        attention_entropy=np.array(attention_entropy, dtype=np.float32),
        metadata=np.array(json.dumps(metadata), dtype=object),
    )


def one_hot_logits(y: np.ndarray, n_classes: int = 2, scale: float = 12.0) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    out = np.full((len(y), n_classes), -scale, dtype=np.float32)
    out[np.arange(len(y)), y] = scale
    return out


PROPOSED = {
    "synthetic_abmil_transfer": "supervised_pretrained",
    "synthetic_abmil_knn": "knn_supervised_pretrained",
}
