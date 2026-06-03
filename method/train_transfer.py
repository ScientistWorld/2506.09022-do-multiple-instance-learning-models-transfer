#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsClassifier

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from data.synthetic_mil import load_dataset
from method.abmil import ABMIL, transfer_backbone


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def as_batch(bag: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(np.asarray(bag, dtype=np.float32), device=device).unsqueeze(0)


def train_model(
    model: ABMIL,
    bags: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    min_epochs: int = 4,
    patience: int = 4,
    label: str = "model",
) -> dict[str, float]:
    model.to(device)
    counts = np.bincount(labels[train_idx], minlength=int(labels.max()) + 1).astype(np.float32)
    sample_weight = 1.0 / np.maximum(counts[labels[train_idx]], 1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    stale = 0

    for epoch in range(epochs):
        model.train()
        order = np.random.choice(train_idx, size=len(train_idx), replace=True, p=sample_weight / sample_weight.sum())
        losses = []
        for i in order:
            x = as_batch(bags[i], device)
            y = torch.tensor([int(labels[i])], device=device)
            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        val_loss = evaluate_loss(model, bags, labels, val_idx, device)
        if val_loss < best_val:
            best_val = val_loss
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        print(
            f"[train_transfer] {label} epoch {epoch + 1}/{epochs} "
            f"train_loss={float(np.mean(losses)):.4f} val_loss={val_loss:.4f} "
            f"best_val={best_val:.4f} stale={stale}",
            flush=True,
        )
        if epoch + 1 >= min_epochs and stale >= patience:
            break
    model.load_state_dict(best_state)
    return {"best_val_loss": best_val, "epochs_ran": epoch + 1, "last_train_loss": float(np.mean(losses))}


@torch.no_grad()
def evaluate_loss(model: ABMIL, bags: np.ndarray, labels: np.ndarray, idx: np.ndarray, device: torch.device) -> float:
    model.eval()
    losses = []
    for i in idx:
        x = as_batch(bags[i], device)
        y = torch.tensor([int(labels[i])], device=device)
        logits, _, _ = model(x)
        losses.append(float(F.cross_entropy(logits, y).cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def predict(model: ABMIL, bags: np.ndarray, labels: np.ndarray, idx: np.ndarray, device: torch.device) -> dict[str, object]:
    model.eval()
    logits, y_true, features, attentions = [], [], [], []
    for i in idx:
        x = as_batch(bags[i], device)
        out, attn, feats = model(x, return_attention=True)
        logits.append(out.squeeze(0).cpu().numpy())
        features.append(feats.squeeze(0).cpu().numpy())
        attentions.append(attn.squeeze(0).cpu().numpy())
        y_true.append(int(labels[i]))
    return {
        "logits": np.asarray(logits, dtype=np.float32),
        "y_true": np.asarray(y_true, dtype=np.int64),
        "features": np.asarray(features, dtype=np.float32),
        "attention_entropy": float(np.mean([-(a * np.log(a + 1e-9)).sum() / np.log(len(a)) for a in attentions])),
    }


def model_kwargs(feature_dim: int, classes: int) -> dict[str, object]:
    return {
        "in_dim": feature_dim,
        "num_classes": classes,
        "embed_dim": 512,
        "attn_dim": 128,
        "hidden_dims": [],
        "dropout": 0.25,
    }


def count_params(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1_000_000.0


def save_prediction(path: Path, prediction: dict[str, object], metadata: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        logits=prediction["logits"],
        y_true=prediction["y_true"],
        attention_entropy=np.array(prediction["attention_entropy"], dtype=np.float32),
        metadata=np.array(json.dumps(metadata), dtype=object),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/synthetic_mil/synthetic_mil.npz")
    parser.add_argument("--output-dir", default="outputs/synthetic_mil")
    parser.add_argument("--epochs-source", type=int, default=14)
    parser.add_argument("--epochs-target", type=int, default=14)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
    seed_everything(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")
    ds = load_dataset(args.data)
    source, target = ds["source"], ds["target"]
    knn_target = ds.get("knn_target", target)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[train_transfer] loaded data feature_dim={ds['feature_dim']} "
        f"source_n={len(source['labels'])} target_n={len(target['labels'])} device={device}",
        flush=True,
    )

    source_model = ABMIL(**model_kwargs(ds["feature_dim"], ds["source_classes"]))
    print("[train_transfer] starting source supervised ABMIL pretraining", flush=True)
    source_stats = train_model(
        source_model,
        source["bags"],
        source["labels"],
        source["splits"]["train"],
        source["splits"]["val"],
        args.epochs_source,
        args.lr,
        args.weight_decay,
        device,
        label="source_pretrain",
    )
    torch.save(source_model.state_dict(), out_dir / "source_pretrained_abmil.pt")
    print(f"[train_transfer] saved source checkpoint stats={source_stats}", flush=True)

    runs = {
        "random_init": {"transfer": False, "reset_attention": False},
        "supervised_pretrained": {"transfer": True, "reset_attention": False},
        "reset_attention": {"transfer": True, "reset_attention": True},
    }
    for run_offset, (name, cfg) in enumerate(runs.items(), start=1):
        seed_everything(args.seed + 1000 * run_offset)
        target_model = ABMIL(**model_kwargs(ds["feature_dim"], ds["target_classes"]))
        if cfg["transfer"]:
            transfer_backbone(source_model, target_model)
        if cfg["reset_attention"]:
            target_model.reset_attention()
        print(f"[train_transfer] starting target run {name}", flush=True)
        target_stats = train_model(
            target_model,
            target["bags"],
            target["labels"],
            target["splits"]["train"],
            target["splits"]["val"],
            args.epochs_target,
            args.lr,
            args.weight_decay,
            device,
            label=name,
        )
        pred = predict(target_model, target["bags"], target["labels"], target["splits"]["test"], device)
        metadata = {
            "experiment": "synthetic_abmil_transfer",
            "method": name,
            "source_training": source_stats,
            "target_training": target_stats,
            "param_count_M": count_params(target_model),
            "seed": args.seed,
            "device": str(device),
        }
        save_prediction(out_dir / f"{name}.npz", pred, metadata)
        torch.save(target_model.state_dict(), out_dir / f"{name}.pt")
        print(f"[train_transfer] saved target run {name} stats={target_stats}", flush=True)

    # Frozen feature transfer: fit KNN on a target training set using frozen
    # slide embeddings from the source-task model, matching the paper's KNN
    # transfer protocol without fine-tuning the aggregator.
    source_model.eval()
    random_feature_model = ABMIL(**model_kwargs(ds["feature_dim"], ds["source_classes"])).to(device).eval()
    for name, feature_model in {"knn_random_features": random_feature_model, "knn_supervised_pretrained": source_model}.items():
        print(f"[train_transfer] extracting frozen features for {name}", flush=True)
        train_pred = predict(
            feature_model,
            knn_target["bags"],
            knn_target["labels"],
            knn_target["splits"]["train"],
            device,
        )
        test_pred = predict(
            feature_model,
            knn_target["bags"],
            knn_target["labels"],
            knn_target["splits"]["test"],
            device,
        )
        k = min(20, len(train_pred["y_true"]))
        clf = KNeighborsClassifier(n_neighbors=k, weights="distance")
        clf.fit(train_pred["features"], train_pred["y_true"])
        probs = clf.predict_proba(test_pred["features"])
        if probs.shape[1] == 1:
            probs = np.column_stack([1 - probs[:, 0], probs[:, 0]])
        pred = {
            "logits": np.log(np.clip(probs, 1e-6, 1.0)),
            "y_true": test_pred["y_true"],
            "attention_entropy": test_pred["attention_entropy"],
        }
        metadata = {
            "experiment": "synthetic_abmil_knn",
            "method": name,
            "param_count_M": count_params(feature_model),
            "seed": args.seed,
            "knn_k": k,
            "device": str(device),
        }
        save_prediction(out_dir / f"{name}.npz", pred, metadata)
        print(f"[train_transfer] saved frozen KNN run {name}", flush=True)


if __name__ == "__main__":
    main()
