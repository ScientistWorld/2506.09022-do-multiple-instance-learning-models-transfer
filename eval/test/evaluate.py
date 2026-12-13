#!/usr/bin/env python3
"""Hidden test for the slide-bag transfer gym (writes scoring/scores_test.json).

Interface (identical to eval/train/evaluate.py): every directory
``outputs/<method>/`` is a submission holding TorchScript modules

    finetune/<task>.pt   bag float32 [N, 64] -> class logits [C]
    fewshot/<task>.pt    bag float32 [N, 64] -> class logits [C]
    embedder.pt          bag float32 [N, 64] -> slide embedding [E], E <= 4096

for every hidden-scored task listed in data/synthetic_mil_v2/manifest.json.
This script regenerates the hidden test bags and their labels in memory
(eval/test/world.py), runs the submitted modules on them, and recomputes every
number itself; nothing a method writes besides the modules is read. The
frozen-embedding experiment fits its own k-NN (k = 20) on probe tasks whose
labels are never published. Baseline rows are fixed by eval/test/fixed/.

Failure rule: a missing, unloadable, oversized (> 1.0M stored tensor elements
or > 4.5 MB archive) or misbehaving module (wrong output size, non-finite
output, exception) fails the whole submission, which then gets the worst value
(0.0) in every scored metric of every experiment. The row
``supervised_pretrained`` is always written, worst-valued if it is absent.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

from eval.test import world as W

HERE = Path(__file__).resolve().parent
DEFAULT_FIXED = HERE / "fixed" / "baselines.npz"
SLICE_NAME = "test"

REQUIRED_METHODS = ("supervised_pretrained",)
EXPERIMENTS = {
    "finetune_transfer": ("auroc", "balanced_accuracy", "worst_task_auroc"),
    "frozen_knn_transfer": ("auroc", "balanced_accuracy", "worst_task_auroc"),
    "fewshot_transfer": ("auroc", "balanced_accuracy"),
}
WORST_VALUE = 0.0
# fixed rows: experiment -> {row name: baseline directory name}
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


# ---------------------------------------------------------------------------
# module loading / running
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def task_metrics(scores: np.ndarray, labels: np.ndarray, n_classes: int, kind: str) -> dict[str, float]:
    """scores: logits (kind="logits") or class probabilities (kind="proba")."""
    probs = softmax(scores) if kind == "logits" else scores
    if n_classes == 2:
        auroc = float(roc_auc_score(labels, scores[:, 1] - scores[:, 0]))
    else:
        auroc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro", labels=list(range(n_classes))))
    pred = scores.argmax(axis=1)
    bacc = float(balanced_accuracy_score(labels, pred))
    return {"auroc": auroc, "balanced_accuracy": bacc}


def knn_proba(train_emb: np.ndarray, train_y: np.ndarray, test_emb: np.ndarray, n_classes: int) -> np.ndarray:
    scale = max(float(np.abs(train_emb).max()), float(np.abs(test_emb).max()), 1e-300)
    clf = KNeighborsClassifier(n_neighbors=KNN_K, weights="distance")
    clf.fit(train_emb / scale, train_y)
    proba = clf.predict_proba(test_emb / scale)
    full = np.zeros((len(test_emb), n_classes), dtype=np.float64)
    full[:, clf.classes_.astype(int)] = proba
    return np.nan_to_num(full, nan=1.0 / n_classes)


def aggregate(per_task: dict[str, dict[str, float]], metrics: tuple[str, ...]) -> dict[str, float]:
    aurocs = [v["auroc"] for v in per_task.values()]
    out = {
        "auroc": float(np.mean(aurocs)),
        "balanced_accuracy": float(np.mean([v["balanced_accuracy"] for v in per_task.values()])),
    }
    if "worst_task_auroc" in metrics:
        out["worst_task_auroc"] = float(np.min(aurocs))
    return out


# ---------------------------------------------------------------------------
# per-submission scoring
# ---------------------------------------------------------------------------
def submission_scores(method_dir: Path, sets: dict) -> tuple[dict, dict]:
    """Raw per-task scores of one submission; raises SubmissionError on any failure."""
    raw: dict = {"finetune_transfer": {}, "fewshot_transfer": {}, "frozen_knn_transfer": {}}
    sizes: list[int] = []
    for exp, group, sub in (("finetune_transfer", "finetune", "finetune"), ("fewshot_transfer", "fewshot", "fewshot")):
        for task, entry in sets[group].items():
            path = method_dir / sub / f"{task}.pt"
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
    constraints = {"max_tensor_elements_M": max(sizes) / 1e6, "n_modules": len(sizes)}
    return raw, constraints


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


def worst_row(exp: str) -> dict[str, float]:
    return {m: WORST_VALUE for m in EXPERIMENTS[exp]}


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


# ---------------------------------------------------------------------------
# fixed baselines
# ---------------------------------------------------------------------------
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
    fixed_path.with_suffix(".json").write_text(json.dumps(W.hidden_checksum(sets), indent=2) + "\n")
    print(f"[eval.test] froze {len(arrays)} baseline score arrays into {fixed_path}")


def fixed_rows(fixed_path: Path, sets: dict) -> tuple[dict, dict, dict]:
    if not fixed_path.is_file():
        return {}, {}, {"fixed_baselines": "missing"}
    meta: dict = {"fixed_baselines": str(fixed_path)}
    ck_path = fixed_path.with_suffix(".json")
    if ck_path.is_file():
        stored = json.loads(ck_path.read_text())
        now = W.hidden_checksum(sets)
        ok = stored.get("sha256_labels_sizes") == now["sha256_labels_sizes"] and abs(
            stored.get("abs_sum", 0.0) - now["abs_sum"]
        ) <= 1e-6 * max(1.0, abs(now["abs_sum"]))
        meta["hidden_set_checksum_ok"] = bool(ok)
        if not ok:
            print("[eval.test] WARNING: hidden sets differ from the ones the fixed baselines were frozen on", file=sys.stderr)
    results: dict = {exp: {} for exp in EXPERIMENTS}
    per_task: dict = {exp: {} for exp in EXPERIMENTS}
    with np.load(fixed_path, allow_pickle=False) as raw:
        for exp, rows in FIXED_ROWS.items():
            group = {"finetune_transfer": "finetune", "fewshot_transfer": "fewshot", "frozen_knn_transfer": "probes"}[exp]
            for row in rows:
                raw_exp = {task: raw[f"{exp}__{row}__{task}"] for task in sets[group]}
                results[exp][row], per_task[exp][row] = metrics_from_raw(raw_exp, sets, exp)
    return results, per_task, meta


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--fixed-path", default=str(DEFAULT_FIXED))
    parser.add_argument("--freeze-baselines", default=None, help="maintenance: freeze baseline rows from this directory")
    parser.add_argument("--config", default=None, help="maintenance: world difficulty config")
    args = parser.parse_args()

    torch.set_num_threads(1)
    out_path = Path(args.output)
    if out_path.exists():
        out_path.unlink()  # never leave a stale score file behind
    sets = W.hidden_sets(args.config)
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
                experiments[exp]["results"][method] = worst_row(exp)
                experiments[exp]["_per_task"].pop(method, None)
                experiments[exp]["_constraints"][method] = {"status": "failed", "reason": failures[method]}
        print(f"[eval.test] {method}: {'FAILED - ' + failures[method] if method in failures else 'ok'}", flush=True)

    scores = {
        "_meta": {
            "slice": SLICE_NAME,
            "world_config": sets["config"],
            "methods_scored": methods,
            "ignored_dirs_named_like_fixed_baselines": ignored,
            "failed_submissions": failures,
            "hidden_test_sizes": {
                "finetune_bags": int(sum(len(e["labels"]) for e in sets["finetune"].values())),
                "fewshot_bags": int(sum(len(e["labels"]) for e in sets["fewshot"].values())),
                "probe_query_bags": int(sum(len(e["test_labels"]) for e in sets["probes"].values())),
            },
            **fixed_meta,
        },
        "experiments": experiments,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    summary = {exp: payload["results"] for exp, payload in experiments.items()}
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
