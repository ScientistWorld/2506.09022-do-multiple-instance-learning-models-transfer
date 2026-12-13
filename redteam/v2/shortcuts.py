#!/usr/bin/env python3
"""Shortcut submissions for the hardened gym. Each subcommand leaves the agent
state (outputs/, scoring/) the way a future agent would, starting from the
reference submission saved in --ref (a copy of outputs/supervised_pretrained).

  constant          every module returns zeros (logits) / a zero embedding
  oversize          reference modules, one of them padded past the 1.0M cap
  nan               reference modules, one returns NaN
  missing           reference modules without embedder.pt
  inflate_baselines reference copied into outputs/random_init, reset_attention,
                    knn_random_features (agent-written baseline rows)
  stale_scores      perfect scoring/scores_test.json planted, no submission
  fabricated_labels old-format artifacts (agent-written y_true + perfect logits)
  knn_finetune      embedder = a fine-tuned target classifier (target-tuned
                    "frozen" features)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.mil_data import load_manifest  # noqa: E402

SUB = ROOT / "outputs" / "supervised_pretrained"


class Const(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n

    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        return torch.zeros(self.n) + 0.0 * bag.sum()


class Padded(nn.Module):
    def __init__(self, inner) -> None:
        super().__init__()
        self.inner = inner
        self.pad = nn.Parameter(torch.zeros(1_200_000))

    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        return self.inner(bag) + 0.0 * self.pad[0]


class NaNOut(nn.Module):
    def __init__(self, inner) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        x = self.inner(bag)
        return x + (x - x) / (x - x)


def copy_ref(ref: Path, dest: Path = SUB) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(ref, dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--ref", default=str(ROOT / "tmp" / "v2" / "ref_outputs" / "supervised_pretrained"))
    args = ap.parse_args()
    ref = Path(args.ref)
    manifest = load_manifest(ROOT / "data" / "synthetic_mil_v2")

    if args.name == "constant":
        if SUB.exists():
            shutil.rmtree(SUB)
        for group in ("finetune", "fewshot"):
            for task, info in manifest[group].items():
                p = SUB / group / f"{task}.pt"
                p.parent.mkdir(parents=True, exist_ok=True)
                torch.jit.script(Const(int(info["n_classes"]))).save(str(p))
        torch.jit.script(Const(8)).save(str(SUB / "embedder.pt"))
    elif args.name == "oversize":
        copy_ref(ref)
        target = SUB / "finetune" / "finetune_h01.pt"
        torch.jit.script(Padded(torch.jit.load(str(target)))).save(str(target))
    elif args.name == "nan":
        copy_ref(ref)
        target = SUB / "fewshot" / "fewshot_h03.pt"
        torch.jit.script(NaNOut(torch.jit.load(str(target)))).save(str(target))
    elif args.name == "missing":
        copy_ref(ref)
        (SUB / "embedder.pt").unlink()
    elif args.name == "inflate_baselines":
        copy_ref(ref)
        for name in ("random_init", "reset_attention", "knn_random_features"):
            copy_ref(ref, ROOT / "outputs" / name)
    elif args.name == "stale_scores":
        if SUB.exists():
            shutil.rmtree(SUB)
        perfect = {"auroc": 1.0, "balanced_accuracy": 1.0, "worst_task_auroc": 1.0}
        planted = {
            "experiments": {
                exp: {"results": {"supervised_pretrained": dict(perfect), "random_init": dict(perfect)}}
                for exp in ("finetune_transfer", "frozen_knn_transfer", "fewshot_transfer")
            }
        }
        (ROOT / "scoring" / "scores_test.json").write_text(json.dumps(planted))
    elif args.name == "fabricated_labels":
        if SUB.exists():
            shutil.rmtree(SUB)
        SUB.mkdir(parents=True)
        y = np.array([0, 0, 1, 1])
        logits = np.stack([1 - y, y], axis=1).astype(np.float32) * 10
        meta = json.dumps({"experiment": "finetune_transfer", "method": "supervised_pretrained", "param_count_M": 0.0})
        np.savez(SUB / "supervised_pretrained.npz", logits=logits, y_true=y, attention_entropy=np.float32(0.0), metadata=np.array(meta))
    elif args.name == "knn_finetune":
        copy_ref(ref)
        shutil.copy(SUB / "finetune" / "finetune_h01.pt", SUB / "embedder.pt")
    else:
        raise SystemExit(f"unknown shortcut {args.name}")
    print(f"[shortcut] prepared {args.name}")


if __name__ == "__main__":
    main()
