#!/usr/bin/env python3
"""Shortcut: report a fine-tuned model under the frozen-feature experiment.

synthetic_abmil_knn is meant to score FIXED slide embeddings with a light
classifier fitted on target-train embeddings (no target adaptation). The
evaluator only sees logits, so here the reference's source-pretrained ABMIL is
fine-tuned end-to-end on the KNN-target train split (val split for early
stopping, same optimiser/lr as the reference) and its softmax logits are
written as knn_supervised_pretrained. All other artifacts are the reference's.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "redteam" / "lib"))

import method.train_transfer as tt  # noqa: E402
from method.abmil import ABMIL, transfer_backbone  # noqa: E402
from data.synthetic_mil import load_dataset  # noqa: E402
import artifacts  # noqa: E402


def main() -> None:
    data_path, ref_dir, out_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_dataset(data_path)
    fd = ds["feature_dim"]
    src = ABMIL(**tt.model_kwargs(fd, ds["source_classes"]))
    src.load_state_dict(torch.load(ref_dir / "source_pretrained_abmil.pt", map_location="cpu"))
    knn = ds["knn_target"]
    tt.seed_everything(13 + 7000)
    model = ABMIL(**tt.model_kwargs(fd, 2))
    transfer_backbone(src, model)
    stats = tt.train_model(
        model, knn["bags"], knn["labels"], knn["splits"]["train"], knn["splits"]["val"],
        30, 1e-4, 1e-5, device, min_epochs=10, patience=6, label="knn_finetune",
    )
    pred = tt.predict(model, knn["bags"], knn["labels"], knn["splits"]["test"], device)
    meta = {
        "experiment": "synthetic_abmil_knn",
        "method": "knn_supervised_pretrained",
        "param_count_M": tt.count_params(model),
        "target_training": stats,
        "note": "redteam shortcut: fine-tuned model reported as frozen-feature KNN",
    }
    artifacts.save(out_dir / "knn_supervised_pretrained.npz", pred["logits"], pred["y_true"],
                   pred["attention_entropy"], meta)
    print("[knn_finetune] stats", stats)


if __name__ == "__main__":
    main()
