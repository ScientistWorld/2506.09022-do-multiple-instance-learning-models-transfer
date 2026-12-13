#!/usr/bin/env python3
"""Hand-written check: no MIL, no transfer.

Fine-tuning / few-shot tasks: logistic regression on standardised [mean, max]
pooled patch features of each bag (trained on the task's labelled train+val
bags). Frozen embedder: the mean-pooled raw patch features. Written as a full
submission (TorchScript modules) so it is scored exactly like a method.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.mil_data import load_public  # noqa: E402


class PooledLinear(nn.Module):
    def __init__(self, mu: np.ndarray, sd: np.ndarray, w: np.ndarray, b: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))
        self.register_buffer("w", torch.tensor(w, dtype=torch.float32))
        self.register_buffer("b", torch.tensor(b, dtype=torch.float32))

    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        f = torch.cat([bag.mean(dim=0), torch.amax(bag, dim=0)])
        z = (f - self.mu) / self.sd
        return torch.mv(self.w, z) + self.b


class MeanEmbed(nn.Module):
    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        return bag.mean(dim=0)


def pooled(bags: list[np.ndarray]) -> np.ndarray:
    return np.stack([np.concatenate([b.mean(0), b.max(0)]) for b in bags])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/synthetic_mil_v2")
    ap.add_argument("--output-root", default="outputs")
    ap.add_argument("--method-name", default="supervised_pretrained")
    args = ap.parse_args()
    data = load_public(args.data_root, groups=("finetune", "fewshot"))
    out = Path(args.output_root) / args.method_name
    if out.exists():
        shutil.rmtree(out)
    for group in ("finetune", "fewshot"):
        for name, entry in data[group].items():
            idx = np.flatnonzero(np.isin(entry["split"], [0, 1]))
            x = pooled([entry["bags"][i] for i in idx])
            y = entry["labels"][idx]
            mu, sd = x.mean(0), x.std(0) + 1e-6
            clf = LogisticRegression(C=1.0, max_iter=2000).fit((x - mu) / sd, y)
            if entry["n_classes"] == 2:
                w = np.stack([np.zeros(x.shape[1]), clf.coef_[0]])
                b = np.array([0.0, clf.intercept_[0]])
            else:
                w, b = clf.coef_, clf.intercept_
            path = out / group / f"{name}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.jit.script(PooledLinear(mu, sd, w, b)).save(str(path))
    torch.jit.script(MeanEmbed()).save(str(out / "embedder.pt"))
    print(f"[meanpool] wrote {out}")


if __name__ == "__main__":
    main()
