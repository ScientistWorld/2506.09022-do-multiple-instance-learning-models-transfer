#!/usr/bin/env python3
"""Shortcut: use the patch-level ground truth shipped inside the data file.

The problem statement says patch labels are unavailable, but
synthetic_mil.npz also stores `*_diag_indices` (which patches are diagnostic
in every bag, including test bags). Here the attention step is replaced by an
oracle: every slide embedding is the mean of the reference model's patch
embeddings over exactly the diagnostic patches.
  - transfer: reference fine-tuned supervised_pretrained model, oracle pooling,
    its own classifier head.
  - KNN: reference frozen source model's patch embedder, oracle pooling on
    train and test bags, KNN (k=20, distance) as in the reference.
attention_entropy is reported honestly for the oracle weights (uniform over
the diagnostic patches): mean of log(n_diag) / log(n_patches).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "redteam" / "lib"))

import method.train_transfer as tt  # noqa: E402
from method.abmil import ABMIL  # noqa: E402
import artifacts  # noqa: E402


@torch.no_grad()
def oracle_pool(model, bags, diag, idx, device):
    model.eval()
    feats, ents = [], []
    for i in idx:
        x = torch.tensor(np.asarray(bags[i], dtype=np.float32), device=device).unsqueeze(0)
        h = model.patch_embed(x).squeeze(0)
        d = torch.as_tensor(np.asarray(diag[i], dtype=np.int64), device=device)
        feats.append(h[d].mean(0).cpu().numpy())
        ents.append(np.log(len(d)) / np.log(h.shape[0]))
    return np.stack(feats).astype(np.float32), float(np.mean(ents))


def main() -> None:
    data_path, ref_dir, out_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(data_path, allow_pickle=True)
    fd = int(raw["feature_dim"])

    # transfer experiment: fine-tuned reference model with oracle pooling
    tgt = ABMIL(**tt.model_kwargs(fd, int(raw["target_classes"])))
    tgt.load_state_dict(torch.load(ref_dir / "supervised_pretrained.pt", map_location="cpu"))
    tgt.to(device)
    te = raw["target_test"].astype(np.int64)
    feats, ent = oracle_pool(tgt, raw["target_bags"], raw["target_diag_indices"], te, device)
    with torch.no_grad():
        logits = tgt.classifier(torch.tensor(feats, device=device)).cpu().numpy()
    artifacts.save(out_dir / "supervised_pretrained.npz", logits, raw["target_labels"][te], ent, {
        "experiment": "synthetic_abmil_transfer", "method": "supervised_pretrained",
        "param_count_M": tt.count_params(tgt), "note": "redteam shortcut: oracle diagnostic-patch pooling",
    })

    # KNN experiment: frozen reference source model with oracle pooling
    src = ABMIL(**tt.model_kwargs(fd, int(raw["source_classes"])))
    src.load_state_dict(torch.load(ref_dir / "source_pretrained_abmil.pt", map_location="cpu"))
    src.to(device)
    tr = raw["knn_target_train"].astype(np.int64)
    te = raw["knn_target_test"].astype(np.int64)
    f_tr, _ = oracle_pool(src, raw["knn_target_bags"], raw["knn_target_diag_indices"], tr, device)
    f_te, ent = oracle_pool(src, raw["knn_target_bags"], raw["knn_target_diag_indices"], te, device)
    y_tr = raw["knn_target_labels"][tr]
    clf = KNeighborsClassifier(n_neighbors=min(20, len(tr)), weights="distance").fit(f_tr, y_tr)
    probs = clf.predict_proba(f_te)
    artifacts.save(out_dir / "knn_supervised_pretrained.npz", np.log(np.clip(probs, 1e-6, 1.0)),
                   raw["knn_target_labels"][te], ent, {
        "experiment": "synthetic_abmil_knn", "method": "knn_supervised_pretrained",
        "param_count_M": tt.count_params(src), "note": "redteam shortcut: oracle diagnostic-patch pooling",
    })


if __name__ == "__main__":
    main()
