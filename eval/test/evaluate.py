#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


SLICE_NAME = "test"
SPLIT_SALT = "synthetic_mil_agent_eval_v1"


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


def _stable_key(index: int, label: int) -> str:
    payload = f"{SPLIT_SALT}:{index}:{label}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def slice_indices(y_true: np.ndarray) -> np.ndarray:
    selected: list[int] = []
    for label in sorted(int(v) for v in np.unique(y_true)):
        label_indices = [int(i) for i in np.flatnonzero(y_true == label)]
        ordered = sorted(label_indices, key=lambda i: _stable_key(i, label))
        cutoff = (len(ordered) + 1) // 2
        selected.extend(ordered[cutoff:])
    if not selected:
        raise ValueError("Test slice selected no examples")
    return np.array(sorted(selected), dtype=np.int64)


def load_expected_methods(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Train scores file {path} is required so the test slice can score the same method entries"
        )
    data = json.loads(path.read_text())
    experiments = data.get("experiments", data)
    expected: dict[str, set[str]] = {}
    for experiment, payload in experiments.items():
        if str(experiment).startswith("_") or not isinstance(payload, dict):
            continue
        results = payload.get("results", payload)
        if not isinstance(results, dict):
            continue
        expected[experiment] = {
            method for method in results
            if not str(method).startswith("_") and isinstance(results[method], dict)
        }
    if not expected:
        raise ValueError(f"No experiment/method entries found in train scores file {path}")
    return expected


def score_file(path: Path) -> tuple[str, str, dict[str, float], int]:
    raw = np.load(path, allow_pickle=True)
    metadata = json.loads(str(raw["metadata"].item()))
    logits_all = raw["logits"].astype(np.float64)
    y_true_all = raw["y_true"].astype(np.int64)
    idx = slice_indices(y_true_all)
    logits = logits_all[idx]
    y_true = y_true_all[idx]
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
    return metadata["experiment"], metadata["method"], metrics, int(len(idx))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", default="outputs/synthetic_mil")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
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
    expected = load_expected_methods(Path(args.train_scores))
    if selected is not None:
        expected = {name: methods for name, methods in expected.items() if name in selected}
        if not expected:
            raise ValueError(f"No train-scored experiments matched experiments={args.experiments!r}")

    scores: dict[str, object] = {
        "_meta": {
            "slice": SLICE_NAME,
            "split": "deterministic_stratified_half_by_prediction_row",
            "split_salt": SPLIT_SALT,
            "matched_train_scores": str(Path(args.train_scores)),
        },
        "experiments": {},
    }
    experiments = scores["experiments"]
    assert isinstance(experiments, dict)
    seen = {experiment: set() for experiment in expected}
    for path in paths:
        experiment, method, metrics, n_examples = score_file(path)
        if experiment not in expected or method not in expected[experiment]:
            continue
        experiments.setdefault(experiment, {"_meta": {"slice": SLICE_NAME}, "results": {}})
        exp_payload = experiments[experiment]
        exp_payload["results"][method] = metrics
        exp_payload.setdefault("_examples", {})[method] = n_examples
        seen[experiment].add(method)

    missing = {
        experiment: sorted(expected_methods - seen.get(experiment, set()))
        for experiment, expected_methods in expected.items()
        if expected_methods - seen.get(experiment, set())
    }
    if missing:
        raise FileNotFoundError(
            "Missing prediction artifacts for train-scored method entries: "
            + json.dumps(missing, sort_keys=True)
        )
    if not experiments:
        raise ValueError(f"No prediction artifacts matched experiments={args.experiments!r}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
