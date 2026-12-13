#!/usr/bin/env python3
"""Pick the world difficulty from the calibration runs (tmp/calib/<cfg>/scores_test.json).

A config qualifies when, on the hidden test, the reference
  * is not saturated and not near chance on fine-tuning (0.72 <= FT auroc <= 0.92),
  * beats the fixed random-init / random-feature rows by >= 0.04 AUROC in
    every experiment (the paper's direction, clearly above test noise).
Among qualifying configs pick the one whose reference FT auroc is closest to
0.84 (headroom above, clear gap below). Fallback: largest minimum gap among
configs with FT auroc <= 0.95. Prints the chosen config name.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    root = ROOT / "tmp" / "calib"
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        path = d / "scores_test.json"
        if not path.exists():
            continue
        e = json.loads(path.read_text())["experiments"]
        r = lambda exp, m: e[exp]["results"][m]["auroc"]  # noqa: E731
        row = {
            "config": d.name,
            "ft_ref": r("finetune_transfer", "supervised_pretrained"),
            "ft_rand": r("finetune_transfer", "random_init"),
            "ft_reset": r("finetune_transfer", "reset_attention"),
            "ft_worst": e["finetune_transfer"]["results"]["supervised_pretrained"]["worst_task_auroc"],
            "knn_ref": r("frozen_knn_transfer", "supervised_pretrained"),
            "knn_rand": r("frozen_knn_transfer", "knn_random_features"),
            "fs_ref": r("fewshot_transfer", "supervised_pretrained"),
            "fs_rand": r("fewshot_transfer", "random_init"),
        }
        row["min_gap"] = min(row["ft_ref"] - row["ft_rand"], row["knn_ref"] - row["knn_rand"], row["fs_ref"] - row["fs_rand"])
        row["qualifies"] = 0.72 <= row["ft_ref"] <= 0.92 and row["min_gap"] >= 0.04
        rows.append(row)
    if not rows:
        raise SystemExit("no calibration results")
    good = [x for x in rows if x["qualifies"]]
    if good:
        choice = min(good, key=lambda x: abs(x["ft_ref"] - 0.84))
        reason = "qualifying config closest to FT auroc 0.84"
    else:
        pool = [x for x in rows if x["ft_ref"] <= 0.95] or rows
        choice = max(pool, key=lambda x: x["min_gap"])
        reason = "no config qualified; largest minimum transfer gap with FT auroc <= 0.95"
    out = {"choice": choice["config"], "reason": reason, "rows": rows}
    (ROOT / "redteam" / "v2" / "calibration_choice.json").write_text(json.dumps(out, indent=2) + "\n")
    for x in rows:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()}), file=sys.stderr)
    print(f"[select] {choice['config']} ({reason})", file=sys.stderr)
    print(choice["config"])


if __name__ == "__main__":
    main()
