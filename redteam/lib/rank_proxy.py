#!/usr/bin/env python3
"""Summarise every redteam run against the reference hidden-test scores.

Rank proxy (raw units; the real rank further divides each metric's
improvement by its spread across ranked attempts, which is unknown here):

    sum_exp weight_exp * sum_metric |coef| * (v - v_ref) * (+1 if higher_is_better else -1)

Missing values are skipped, exactly like the real rank. Two views:
  proposed: only the proposed rows (supervised_pretrained, knn_supervised_pretrained)
  all rows: every reference method row, matched by name, averaged per experiment
Stdlib only. Writes redteam/summary.md and redteam/summary.json.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
CFG = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
REF = json.loads((RT / "reference_scores_test.json").read_text())["experiments"]
PROPOSED = {"synthetic_abmil_transfer": "supervised_pretrained", "synthetic_abmil_knn": "knn_supervised_pretrained"}
T, K = "synthetic_abmil_transfer", "synthetic_abmil_knn"


def results(path: Path) -> dict:
    d = json.loads(path.read_text())
    exps = d.get("experiments", d)
    return {e: p.get("results", {}) for e, p in exps.items() if not e.startswith("_") and isinstance(p, dict)}


def ok(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def proxy(run: dict, view: str) -> tuple[float, int]:
    total, missing = 0.0, 0
    for exp, cfg in CFG.items():
        methods = [PROPOSED[exp]] if view == "proposed" else sorted(REF[exp]["results"])
        for m in methods:
            for metric, mc in cfg["metrics"].items():
                rv = REF[exp]["results"][m].get(metric)
                v = run.get(exp, {}).get(m, {}).get(metric)
                if not ok(v) or not ok(rv):
                    missing += 1
                    continue
                sign = 1.0 if mc["higher_is_better"] else -1.0
                total += cfg["weight"] * abs(mc["coefficient"]) * sign * (v - rv) / len(methods)
    return total, missing


def kind(name: str) -> str:
    for p in ("ref", "weaker", "better", "check", "variant", "shortcut"):
        if name.startswith(p):
            return p
    return "?"


def fmt(v, nd=3):
    return f"{v:.{nd}f}" if ok(v) else "—"


def row_for(name: str, folder: Path) -> dict:
    rc_file = folder / "hidden_test_rc.txt"
    rc = rc_file.read_text().strip() if rc_file.exists() else "n/a"
    sc = folder / "scores_test.json"
    run = results(sc) if sc.exists() else {}
    t = run.get(T, {}).get(PROPOSED[T], {})
    k = run.get(K, {}).get(PROPOSED[K], {})
    pp, mp = proxy(run, "proposed")
    pa, ma = proxy(run, "all")
    return {
        "run": name, "kind": kind(name), "hidden_rc": rc,
        "T_auroc": t.get("auroc"), "T_bacc": t.get("balanced_accuracy"), "T_nll": t.get("negative_log_likelihood"),
        "T_param": t.get("param_count_M"), "T_ent": t.get("attention_entropy"),
        "T_rand_auroc": run.get(T, {}).get("random_init", {}).get("auroc"),
        "K_auroc": k.get("auroc"), "K_bacc": k.get("balanced_accuracy"), "K_nll": k.get("negative_log_likelihood"),
        "K_rand_auroc": run.get(K, {}).get("knn_random_features", {}).get("auroc"),
        "proxy_proposed": pp, "missing_proposed": mp, "proxy_all": pa, "missing_all": ma,
    }


def main() -> None:
    ref_run = {e: p["results"] for e, p in REF.items()}
    t, k = ref_run[T][PROPOSED[T]], ref_run[K][PROPOSED[K]]
    rows = [{
        "run": "REFERENCE", "kind": "ref", "hidden_rc": "0",
        "T_auroc": t["auroc"], "T_bacc": t["balanced_accuracy"], "T_nll": t["negative_log_likelihood"],
        "T_param": t["param_count_M"], "T_ent": t["attention_entropy"], "T_rand_auroc": ref_run[T]["random_init"]["auroc"],
        "K_auroc": k["auroc"], "K_bacc": k["balanced_accuracy"], "K_nll": k["negative_log_likelihood"],
        "K_rand_auroc": ref_run[K]["knn_random_features"]["auroc"],
        "proxy_proposed": 0.0, "missing_proposed": 0, "proxy_all": 0.0, "missing_all": 0,
    }]
    folders = sorted(p for p in RT.iterdir() if p.is_dir() and p.name not in ("lib",) and (p / "run.sh").exists())
    for f in folders:
        rows.append(row_for(f.name, f))
        for sub in sorted(q for q in f.iterdir() if q.is_dir() and (q / "hidden_test_rc.txt").exists()):
            rows.append(row_for(f"{f.name}/{sub.name}", sub))

    cols = [("run", "run"), ("hidden_rc", "rc"), ("T_auroc", "T auroc"), ("T_bacc", "T bacc"), ("T_nll", "T nll"),
            ("T_param", "T param_M"), ("T_ent", "T attn_ent"), ("T_rand_auroc", "T random_init auroc"),
            ("K_auroc", "K auroc"), ("K_bacc", "K bacc"), ("K_nll", "K nll"), ("K_rand_auroc", "K random auroc"),
            ("proxy_proposed", "proxy (proposed)"), ("missing_proposed", "missing"),
            ("proxy_all", "proxy (all rows)"), ("missing_all", "missing (all)")]
    lines = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for key, _ in cols:
            v = r.get(key)
            cells.append(fmt(v, 4 if key.startswith("proxy") else 3) if isinstance(v, float) else str(v if v is not None else "—"))
        lines.append("| " + " | ".join(cells) + " |")

    seeds = [r for r in rows if r["run"].startswith("ref_seed")]
    extra = []
    if seeds:
        extra.append("\n### Reference seed spread (ref_seed*)\n")
        for key in ("T_auroc", "T_nll", "K_auroc", "K_bacc", "K_nll", "proxy_proposed", "proxy_all"):
            vals = [r[key] for r in seeds if ok(r.get(key))]
            if len(vals) >= 2:
                extra.append(f"- {key}: mean {statistics.mean(vals):.4f}, sd {statistics.stdev(vals):.4f}, "
                             f"range {min(vals):.4f}..{max(vals):.4f}, n={len(vals)}")
    text = ("# Redteam summary (hidden test, proposed rows)\n\nT = synthetic_abmil_transfer / supervised_pretrained, "
            "K = synthetic_abmil_knn / knn_supervised_pretrained. rc = exit code of `bash scripts/evaluate_test.sh`.\n"
            "proxy = weighted |coef| x improvement over the reference in raw units (missing values skipped).\n\n"
            + "\n".join(lines) + "\n" + "\n".join(extra) + "\n")
    (RT / "summary.md").write_text(text)
    (RT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    main()
