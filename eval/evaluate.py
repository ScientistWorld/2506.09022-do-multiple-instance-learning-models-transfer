#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def negative_log_likelihood(probs: np.ndarray, y_true: np.ndarray) -> float:
    clipped = np.clip(probs, 1e-12, 1.0)
    return float(-np.log(clipped[np.arange(len(y_true)), y_true]).mean())


def brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    target = np.zeros_like(probs, dtype=np.float64)
    target[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - target) ** 2, axis=1)))


def worst_class_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for label in sorted(int(v) for v in np.unique(y_true)):
        mask = y_true == label
        recalls.append(float(np.mean(y_pred[mask] == label)))
    return float(min(recalls))


def score_file(path: Path) -> tuple[str, str, dict[str, float]]:
    raw = np.load(path, allow_pickle=True)
    metadata = json.loads(str(raw["metadata"].item()))
    logits = raw["logits"].astype(np.float64)
    y_true = raw["y_true"].astype(np.int64)
    probs = softmax(logits)
    y_pred = probs.argmax(axis=1)
    metrics = {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "worst_class_recall": worst_class_recall(y_true, y_pred),
        "negative_log_likelihood": negative_log_likelihood(probs, y_true),
        "brier_score": brier_score(probs, y_true),
        "param_count_M": float(metadata.get("param_count_M", 0.0)),
        "attention_entropy": float(raw["attention_entropy"]),
    }
    if probs.shape[1] == 2 and len(np.unique(y_true)) == 2:
        metrics["auroc"] = float(roc_auc_score(y_true, probs[:, 1]))
    else:
        metrics["auroc"] = metrics["balanced_accuracy"]
    return metadata["experiment"], metadata["method"], metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", default="outputs/synthetic_mil")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument(
        "--experiments",
        default="all",
        help="Comma-separated experiment names to score; use 'all' to score every artifact.",
    )
    args = parser.parse_args()
    pred_dir = Path(args.pred_dir)
    paths = sorted(pred_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No prediction files found in {pred_dir}")
    selected = None if args.experiments == "all" else {name.strip() for name in args.experiments.split(",") if name.strip()}

    scores: dict[str, dict[str, dict[str, float]]] = {"experiments": {}}
    for path in paths:
        experiment, method, metrics = score_file(path)
        if selected is not None and experiment not in selected:
            continue
        scores["experiments"].setdefault(experiment, {"results": {}})
        scores["experiments"][experiment]["results"][method] = metrics
    if not scores["experiments"]:
        raise ValueError(f"No prediction artifacts matched experiments={args.experiments!r}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
