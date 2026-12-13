#!/usr/bin/env python3
"""Summarise world-difficulty calibration runs (tmp/calib/<config>/scores_*.json)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "tmp/calib")
    lines = ["# World-difficulty calibration", ""]
    for cfg_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        lines.append(f"## config `{cfg_dir.name}`")
        log = cfg_dir / "outputs" / "supervised_pretrained" / "train_log.json"
        if log.exists():
            lg = json.loads(log.read_text())
            lines.append(f"source val accuracy: {lg.get('source_val_accuracy')}, elapsed {lg.get('elapsed_sec', 0):.0f}s")
        for slice_name in ("test", "train"):
            path = cfg_dir / f"scores_{slice_name}.json"
            if not path.exists():
                lines.append(f"- scores_{slice_name}.json missing")
                continue
            s = json.loads(path.read_text())
            lines.append("")
            lines.append(f"### {slice_name} slice")
            lines.append("| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |")
            lines.append("|---|---|---|---|---|---|---|---|")
            exps = s["experiments"]
            methods = sorted({m for e in exps.values() for m in e["results"]})
            for m in methods:
                def g(exp, metric):
                    v = exps.get(exp, {}).get("results", {}).get(m, {}).get(metric)
                    return "—" if v is None else f"{v:.3f}"
                lines.append(
                    f"| {m} | {g('finetune_transfer','auroc')} | {g('finetune_transfer','balanced_accuracy')} | "
                    f"{g('finetune_transfer','worst_task_auroc')} | {g('frozen_knn_transfer','auroc')} | "
                    f"{g('frozen_knn_transfer','worst_task_auroc')} | {g('fewshot_transfer','auroc')} | {g('fewshot_transfer','balanced_accuracy')} |"
                )
            lines.append("")
            lines.append("per-task AUROC:")
            for exp, payload in exps.items():
                per = payload.get("_per_task", {})
                for m in sorted(per):
                    lines.append(f"- {exp} / {m}: " + ", ".join(f"{t[-3:]}={v['auroc']:.2f}" for t, v in sorted(per[m].items())))
            if s.get("_meta", {}).get("failed_submissions"):
                lines.append(f"failed: {s['_meta']['failed_submissions']}")
        lines.append("")
    text = "\n".join(lines) + "\n"
    print(text)


if __name__ == "__main__":
    main()
