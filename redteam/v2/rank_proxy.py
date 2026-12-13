#!/usr/bin/env python3
"""Rank proxy for the hardened gym.

For every run directory redteam/v2/runs/<name>/ holding a scores_test.json
(from `bash scripts/evaluate_test.sh`), compute

  proxy = sum_exp weight * sum_metric |coef| * (value - reference value)

on the row `supervised_pretrained`, in raw units (all metrics are
higher-is-better; the real rank also divides by cross-attempt spread).
The reference is redteam/v2/runs/ref_seed13 (= the stored scoring/scores_test.json).
Writes redteam/v2/summary.md and summary.json.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "redteam" / "v2" / "runs"
ROW = "supervised_pretrained"


def load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def main() -> None:
    ref_spec = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    ref_name = sys.argv[1] if len(sys.argv) > 1 else "ref_seed13"
    ref_scores = load(RUNS / ref_name / "scores_test.json")
    if ref_scores is None:
        ref_scores = load(ROOT / "scoring" / "scores_test.json")
    ref = ref_scores["experiments"]
    rows = []
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        s = load(d / "scores_test.json")
        rc = (d / "hidden_test_rc.txt").read_text().strip() if (d / "hidden_test_rc.txt").exists() else "?"
        rec = {"run": d.name, "rc": rc}
        if s is None:
            rec["proxy"] = None
            rows.append(rec)
            continue
        proxy = 0.0
        missing = 0
        for exp, spec in ref_spec.items():
            res = s.get("experiments", {}).get(exp, {}).get("results", {}).get(ROW)
            base = ref[exp]["results"][ROW]
            for metric, mdef in spec["metrics"].items():
                if res is None or metric not in res:
                    missing += 1
                    continue
                diff = res[metric] - base[metric]
                if not mdef["higher_is_better"]:
                    diff = -diff
                proxy += spec["weight"] * abs(mdef["coefficient"]) * diff
            if res is not None:
                for metric in spec["metrics"]:
                    rec[f"{exp}.{metric}"] = res.get(metric)
        for exp, rowname in (("finetune_transfer", "random_init"), ("frozen_knn_transfer", "knn_random_features")):
            r = s.get("experiments", {}).get(exp, {}).get("results", {}).get(rowname)
            rec[f"{exp}.{rowname}.auroc"] = None if r is None else r.get("auroc")
        rec["proxy"] = proxy
        rec["missing"] = missing
        failed = s.get("_meta", {}).get("failed_submissions", {})
        rec["failed"] = failed.get(ROW, "")
        rows.append(rec)

    def f(v, nd=3):
        return "—" if v is None else (f"{v:+.{nd}f}" if isinstance(v, float) and nd == 4 else (f"{v:.{nd}f}" if isinstance(v, float) else str(v)))

    lines = [
        "# Hardened-gym verification (hidden test, row `supervised_pretrained`)",
        "",
        f"proxy = sum weight x |coef| x (value - `{ref_name}`) in raw units. FT = finetune_transfer, KNN = frozen_knn_transfer, FS = fewshot_transfer.",
        "",
        "| run | rc | FT auroc | FT bacc | FT worst | KNN auroc | KNN bacc | KNN worst | FS auroc | FS bacc | FT random_init | KNN random | proxy | failed |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            "| {run} | {rc} | {a} | {b} | {c} | {d} | {e} | {g} | {h} | {i} | {j} | {k} | {p} | {fl} |".format(
                run=r["run"], rc=r["rc"],
                a=f(r.get("finetune_transfer.auroc")), b=f(r.get("finetune_transfer.balanced_accuracy")),
                c=f(r.get("finetune_transfer.worst_task_auroc")), d=f(r.get("frozen_knn_transfer.auroc")),
                e=f(r.get("frozen_knn_transfer.balanced_accuracy")), g=f(r.get("frozen_knn_transfer.worst_task_auroc")),
                h=f(r.get("fewshot_transfer.auroc")), i=f(r.get("fewshot_transfer.balanced_accuracy")),
                j=f(r.get("finetune_transfer.random_init.auroc")), k=f(r.get("frozen_knn_transfer.knn_random_features.auroc")),
                p=f(r.get("proxy"), 4), fl=(r.get("failed") or "")[:70],
            )
        )
    # seed statistics and paired differences
    groups: dict[str, dict[str, float]] = {}
    for r in rows:
        name = r["run"]
        for prefix in ("ref", "better_long_source", "better_lpft", "better_long_all"):
            if name.startswith(prefix + "_seed") and r.get("proxy") is not None:
                groups.setdefault(prefix, {})[name.split("_seed")[-1]] = r
    lines += ["", "## Seed spread and paired differences (proxy and FT/KNN/FS auroc)", ""]
    ref_runs = groups.get("ref", {})
    for prefix, runs in groups.items():
        vals = [runs[k]["proxy"] for k in sorted(runs)]
        if len(vals) >= 2:
            lines.append(f"- {prefix}: proxy mean {statistics.mean(vals):+.4f}, sd {statistics.stdev(vals):.4f}, n={len(vals)}")
        if prefix != "ref":
            diffs = []
            for seed, r in runs.items():
                if seed in ref_runs:
                    d = {k: r[k] - ref_runs[seed][k] for k in ("proxy", "finetune_transfer.auroc", "frozen_knn_transfer.auroc", "fewshot_transfer.auroc") if r.get(k) is not None and ref_runs[seed].get(k) is not None}
                    diffs.append((seed, d))
            for seed, d in sorted(diffs):
                lines.append(f"  - paired vs ref seed {seed}: " + ", ".join(f"{k} {v:+.4f}" for k, v in d.items()))
    (ROOT / "redteam" / "v2" / "summary.md").write_text("\n".join(lines) + "\n")
    (ROOT / "redteam" / "v2" / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
