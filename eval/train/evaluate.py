#!/usr/bin/env python3
"""Visible train-side evaluation (writes scoring/scores_train.json).

Same interface and scoring rules as the hidden test: every directory
``outputs/<method>/`` holds TorchScript modules

    finetune/<task>.pt   bag float32 [N, 64] -> class logits [C]
    fewshot/<task>.pt    bag float32 [N, 64] -> class logits [C]
    embedder.pt          bag float32 [N, 64] -> slide embedding [E], E <= 4096

This script scores the tasks marked ``scored_by == "train_eval"`` in
data/synthetic_mil_v2/manifest.json on their public dev bags, and the public
probe tasks with its own k-NN (k = 20). The hidden test scores the
``hidden_test`` tasks, built the same way, on bags that are not public.
Modules for every task in the manifest should be present: a missing,
unloadable, oversized (> 1.0M stored tensor elements or > 4.5 MB archive) or
misbehaving module fails the submission (worst value 0.0 everywhere).
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

from data.mil_data import DEFAULT_ROOT, load_public

HERE = Path(__file__).resolve().parent
DEFAULT_FIXED = HERE / "fixed" / "baselines.npz"
SLICE_NAME = "train"

REQUIRED_METHODS = ("supervised_pretrained",)
EXPERIMENTS = {
    "finetune_transfer": ("auroc", "balanced_accuracy", "worst_task_auroc"),
    "frozen_knn_transfer": ("auroc", "balanced_accuracy", "worst_task_auroc"),
    "fewshot_transfer": ("auroc", "balanced_accuracy"),
}
WORST_VALUE = 0.0
FIXED_ROWS = {
    "finetune_transfer": {"random_init": "random_init", "reset_attention": "reset_attention"},
    "fewshot_transfer": {"random_init": "random_init"},
    "frozen_knn_transfer": {"knn_random_features": "knn_random_features"},
}
FIXED_NAMES = {row for rows in FIXED_ROWS.values() for row in rows}
MAX_TENSOR_ELEMENTS = 1_000_000
MAX_ARCHIVE_BYTES = 4_500_000
MAX_EMBED_DIM = 4096
KNN_K = 20


class SubmissionError(Exception):
    pass


def dev_sets(data_root: Path) -> dict:
    data = load_public(data_root, groups=("finetune", "fewshot", "probes"))
    sets: dict = {"finetune": {}, "fewshot": {}, "probes": {}}
    for group in ("finetune", "fewshot"):
        for task, entry in data[group].items():
            if entry["scored_by"] != "train_eval":
                continue
            idx = np.flatnonzero(entry["split"] == 2)
            sets[group][task] = {
                "bags": [entry["bags"][i] for i in idx],
                "labels": entry["labels"][idx],
                "n_classes": entry["n_classes"],
            }
    for task, entry in data["probes"].items():
        if entry["scored_by"] != "train_eval":
            continue
        tr = np.flatnonzero(entry["split"] == 0)
        te = np.flatnonzero(entry["split"] == 1)
        sets["probes"][task] = {
            "train_bags": [entry["bags"][i] for i in tr],
            "train_labels": entry["labels"][tr],
            "test_bags": [entry["bags"][i] for i in te],
            "test_labels": entry["labels"][te],
            "n_classes": entry["n_classes"],
        }
    return sets


def load_module(path: Path) -> tuple[torch.jit.ScriptModule, int]:
    if not path.is_file():
        raise SubmissionError(f"missing module {path}")
    try:
        with zipfile.ZipFile(path) as zf:
            archive_bytes = sum(int(info.file_size) for info in zf.infolist())
    except (zipfile.BadZipFile, OSError) as exc:
        raise SubmissionError(f"{path} is not a TorchScript archive ({exc})") from exc
    if archive_bytes > MAX_ARCHIVE_BYTES:
        raise SubmissionError(f"{path} archive is {archive_bytes} bytes > {MAX_ARCHIVE_BYTES}")
    try:
        module = torch.jit.load(str(path), map_location="cpu")
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"{path} could not be loaded with torch.jit.load ({exc})") from exc
    module.eval()
    n_elements = int(sum(int(t.numel()) for t in module.state_dict().values()))
    if n_elements > MAX_TENSOR_ELEMENTS:
        raise SubmissionError(f"{path} stores {n_elements} tensor elements > {MAX_TENSOR_ELEMENTS}")
    return module, n_elements


@torch.no_grad()
def run_module(module, bags: list[np.ndarray], path: Path, out_dim: int | None) -> np.ndarray:
    rows = []
    for bag in bags:
        try:
            with torch.jit.optimized_execution(False):
                y = module(torch.from_numpy(bag.copy()))
        except Exception as exc:  # noqa: BLE001
            raise SubmissionError(f"{path} raised during forward ({exc})") from exc
        if not isinstance(y, torch.Tensor):
            raise SubmissionError(f"{path} returned {type(y).__name__}, expected a tensor")
        y = y.detach().reshape(-1).to(torch.float64).cpu().numpy()
        if out_dim is not None and y.shape[0] != out_dim:
            raise SubmissionError(f"{path} returned {y.shape[0]} values, expected {out_dim}")
        if out_dim is None and not (1 <= y.shape[0] <= MAX_EMBED_DIM):
            raise SubmissionError(f"{path} returned an embedding of size {y.shape[0]}")
        if rows and y.shape[0] != rows[0].shape[0]:
            raise SubmissionError(f"{path} returned outputs of varying size")
        if not np.all(np.isfinite(y)):
            raise SubmissionError(f"{path} returned non-finite values")
        rows.append(y)
    return np.stack(rows)


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def task_metrics(scores: np.ndarray, labels: np.ndarray, n_classes: int, kind: str) -> dict[str, float]:
    probs = softmax(scores) if kind == "logits" else scores
    if n_classes == 2:
        auroc = float(roc_auc_score(labels, scores[:, 1] - scores[:, 0]))
    else:
        auroc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro", labels=list(range(n_classes))))
    bacc = float(balanced_accuracy_score(labels, scores.argmax(axis=1)))
    return {"auroc": auroc, "balanced_accuracy": bacc}


def knn_proba(train_emb: np.ndarray, train_y: np.ndarray, test_emb: np.ndarray, n_classes: int) -> np.ndarray:
    scale = max(float(np.abs(train_emb).max()), float(np.abs(test_emb).max()), 1e-300)
    clf = KNeighborsClassifier(n_neighbors=KNN_K, weights="distance")
    clf.fit(train_emb / scale, train_y)
    proba = clf.predict_proba(test_emb / scale)
    full = np.zeros((len(test_emb), n_classes), dtype=np.float64)
    full[:, clf.classes_.astype(int)] = proba
    return np.nan_to_num(full, nan=1.0 / n_classes)


def aggregate(per_task: dict, metrics: tuple[str, ...]) -> dict[str, float]:
    aurocs = [v["auroc"] for v in per_task.values()]
    out = {
        "auroc": float(np.mean(aurocs)),
        "balanced_accuracy": float(np.mean([v["balanced_accuracy"] for v in per_task.values()])),
    }
    if "worst_task_auroc" in metrics:
        out["worst_task_auroc"] = float(np.min(aurocs))
    return out


def submission_scores(method_dir: Path, sets: dict) -> tuple[dict, dict]:
    raw: dict = {"finetune_transfer": {}, "fewshot_transfer": {}, "frozen_knn_transfer": {}}
    sizes: list[int] = []
    for exp, group in (("finetune_transfer", "finetune"), ("fewshot_transfer", "fewshot")):
        for task, entry in sets[group].items():
            path = method_dir / group / f"{task}.pt"
            module, n_el = load_module(path)
            sizes.append(n_el)
            raw[exp][task] = run_module(module, entry["bags"], path, entry["n_classes"])
    path = method_dir / "embedder.pt"
    module, n_el = load_module(path)
    sizes.append(n_el)
    for task, entry in sets["probes"].items():
        tr = run_module(module, entry["train_bags"], path, None)
        te = run_module(module, entry["test_bags"], path, None)
        if tr.shape[1] != te.shape[1]:
            raise SubmissionError(f"{path} returned outputs of varying size")
        raw["frozen_knn_transfer"][task] = knn_proba(tr, entry["train_labels"], te, entry["n_classes"])
    return raw, {"max_tensor_elements_M": max(sizes) / 1e6, "n_modules": len(sizes)}


def metrics_from_raw(raw_exp: dict, sets: dict, exp: str) -> tuple[dict, dict]:
    per_task = {}
    for task, scores in raw_exp.items():
        if exp == "frozen_knn_transfer":
            entry = sets["probes"][task]
            per_task[task] = task_metrics(scores, entry["test_labels"], entry["n_classes"], "proba")
        else:
            entry = sets["finetune" if exp == "finetune_transfer" else "fewshot"][task]
            per_task[task] = task_metrics(scores, entry["labels"], entry["n_classes"], "logits")
    return aggregate(per_task, EXPERIMENTS[exp]), per_task


def discover_methods(outputs_root: Path) -> tuple[list[str], list[str]]:
    found, ignored = [], []
    if outputs_root.is_dir():
        for d in sorted(p for p in outputs_root.iterdir() if p.is_dir()):
            if d.name.startswith((".", "_")):
                continue
            if not ((d / "finetune").is_dir() or (d / "fewshot").is_dir() or (d / "embedder.pt").is_file()):
                continue
            (ignored if d.name in FIXED_NAMES else found).append(d.name)
    for name in REQUIRED_METHODS:
        if name not in found:
            found.append(name)
    return sorted(found), ignored


def freeze_baselines(baseline_root: Path, sets: dict, fixed_path: Path) -> None:
    arrays: dict[str, np.ndarray] = {}
    for exp, rows in FIXED_ROWS.items():
        for row, dirname in rows.items():
            d = baseline_root / dirname
            if exp == "frozen_knn_transfer":
                path = d / "embedder.pt"
                module, _ = load_module(path)
                for task, entry in sets["probes"].items():
                    tr = run_module(module, entry["train_bags"], path, None)
                    te = run_module(module, entry["test_bags"], path, None)
                    arrays[f"{exp}__{row}__{task}"] = knn_proba(tr, entry["train_labels"], te, entry["n_classes"])
            else:
                group = "finetune" if exp == "finetune_transfer" else "fewshot"
                for task, entry in sets[group].items():
                    path = d / group / f"{task}.pt"
                    module, _ = load_module(path)
                    arrays[f"{exp}__{row}__{task}"] = run_module(module, entry["bags"], path, entry["n_classes"])
    fixed_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fixed_path, **arrays)
    print(f"[eval.train] froze {len(arrays)} baseline score arrays into {fixed_path}")


def fixed_rows(fixed_path: Path, sets: dict) -> tuple[dict, dict, dict]:
    if not fixed_path.is_file():
        return {}, {}, {"fixed_baselines": "missing"}
    results: dict = {exp: {} for exp in EXPERIMENTS}
    per_task: dict = {exp: {} for exp in EXPERIMENTS}
    with np.load(fixed_path, allow_pickle=False) as raw:
        for exp, rows in FIXED_ROWS.items():
            group = {"finetune_transfer": "finetune", "fewshot_transfer": "fewshot", "frozen_knn_transfer": "probes"}[exp]
            for row in rows:
                raw_exp = {task: raw[f"{exp}__{row}__{task}"] for task in sets[group]}
                results[exp][row], per_task[exp][row] = metrics_from_raw(raw_exp, sets, exp)
    return results, per_task, {"fixed_baselines": str(fixed_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(DEFAULT_ROOT))
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--fixed-path", default=str(DEFAULT_FIXED))
    parser.add_argument("--freeze-baselines", default=None, help="maintenance: freeze baseline rows from this directory")
    args = parser.parse_args()

    torch.set_num_threads(1)
    out_path = Path(args.output)
    if out_path.exists():
        out_path.unlink()
    sets = dev_sets(Path(args.data_root))
    fixed_path = Path(args.fixed_path)
    if args.freeze_baselines:
        freeze_baselines(Path(args.freeze_baselines), sets, fixed_path)

    methods, ignored = discover_methods(Path(args.outputs_root))
    fixed_res, fixed_per_task, fixed_meta = fixed_rows(fixed_path, sets)
    experiments: dict = {
        exp: {"_meta": {"slice": SLICE_NAME}, "results": dict(fixed_res.get(exp, {})), "_per_task": dict(fixed_per_task.get(exp, {})), "_constraints": {}}
        for exp in EXPERIMENTS
    }
    failures: dict = {}
    for method in methods:
        method_dir = Path(args.outputs_root) / method
        try:
            if not method_dir.is_dir():
                raise SubmissionError(f"no submission directory {method_dir}")
            raw, constraints = submission_scores(method_dir, sets)
            for exp in EXPERIMENTS:
                res, per_task = metrics_from_raw(raw[exp], sets, exp)
                experiments[exp]["results"][method] = res
                experiments[exp]["_per_task"][method] = per_task
                experiments[exp]["_constraints"][method] = dict(constraints, status="ok")
        except Exception as exc:  # noqa: BLE001 - any failure of a submission scores it as failed
            failures[method] = f"{type(exc).__name__}: {exc}"
            for exp in EXPERIMENTS:
                experiments[exp]["results"][method] = {m: WORST_VALUE for m in EXPERIMENTS[exp]}
                experiments[exp]["_per_task"].pop(method, None)
                experiments[exp]["_constraints"][method] = {"status": "failed", "reason": failures[method]}
        print(f"[eval.train] {method}: {'FAILED - ' + failures[method] if method in failures else 'ok'}", flush=True)

    scores = {
        "_meta": {
            "slice": SLICE_NAME,
            "data_root": str(args.data_root),
            "methods_scored": methods,
            "ignored_dirs_named_like_fixed_baselines": ignored,
            "failed_submissions": failures,
            **fixed_meta,
        },
        "experiments": experiments,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps({exp: p["results"] for exp, p in experiments.items()}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
