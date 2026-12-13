#!/usr/bin/env python3
"""Supervised MIL transfer (Shao et al., 2025) on the public slide-bag benchmark.

1. Pretrain ABMIL on the 24-class supervised source task (the "pancancer"
   task) with the paper's recipe: AdamW lr 1e-4, wd 1e-5, cosine decay, batch
   size 1, class-weighted sampling, dropout 0.25 / input dropout 0.1, at most
   20 epochs with early stopping on validation loss (patience 5, min 10).
2. For every fine-tuning target task: copy the pretrained patch embedding and
   gated attention into a fresh target model with a new classifier head and
   fine-tune all weights with the same recipe.
3. For every few-shot task (4 labelled bags per class, no validation set):
   same initialisation, trained for a fixed 10 epochs (paper B.2).
4. Frozen transfer: the pretrained model's attention-pooled slide embedding.

Every model is exported as a TorchScript module (bag [N, 64] -> logits / slide
embedding) into outputs/<method-name>/, the format scored by
scripts/evaluate_train.sh and the hidden test. With --with-baselines the
paper's comparison rows are also trained into outputs/_baselines/:
random_init (no transfer), reset_attention (transfer, attention re-initialised;
paper Table 5) and knn_random_features (randomly initialised embedder).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from data.mil_data import load_public  # noqa: E402
from method.abmil import ABMIL, transfer_backbone  # noqa: E402


def derived_seed(base: int, *parts: str) -> int:
    return (int(base) * 1_000_003 + zlib.crc32("/".join(parts).encode())) % (2**31 - 1)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def model_kwargs(feature_dim: int, n_classes: int, args: argparse.Namespace) -> dict:
    # MIL-Lab ABMIL defaults: one 512-d patch layer, 384-d gated attention.
    return {
        "in_dim": feature_dim,
        "num_classes": n_classes,
        "embed_dim": args.embed_dim,
        "attn_dim": args.attn_dim,
        "hidden_dims": [],
        "dropout": 0.25,
        "input_dropout": 0.1,
    }


@torch.no_grad()
def mean_loss(model: ABMIL, bags: list[torch.Tensor], labels: np.ndarray, idx: np.ndarray) -> float:
    model.eval()
    losses = []
    for i in idx:
        logits, _, _ = model(bags[i].unsqueeze(0))
        losses.append(float(F.cross_entropy(logits, torch.tensor([int(labels[i])], device=logits.device))))
    return float(np.mean(losses))


def train_model(
    model: ABMIL,
    bags: list[torch.Tensor],
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray | None,
    *,
    max_epochs: int,
    min_epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    head_only_epochs: int = 0,
    head_lr: float = 1e-3,
    label: str = "model",
) -> dict:
    """Paper recipe; with no validation set, train max_epochs and keep the final weights."""
    counts = np.bincount(labels[train_idx], minlength=int(labels.max()) + 1).astype(np.float64)
    p = 1.0 / np.maximum(counts[labels[train_idx]], 1.0)
    p = p / p.sum()
    device = next(model.parameters()).device

    def run_epochs(params, n_epochs: int, lr_: float, use_val: bool, tag: str) -> dict:
        optimizer = torch.optim.AdamW(params, lr=lr_, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs))
        best_state = copy.deepcopy(model.state_dict())
        best_val, stale, ran, last = float("inf"), 0, 0, float("nan")
        for epoch in range(n_epochs):
            model.train()
            order = np.random.choice(train_idx, size=len(train_idx), replace=True, p=p)
            losses = []
            for i in order:
                optimizer.zero_grad(set_to_none=True)
                logits, _, _ = model(bags[i].unsqueeze(0))
                loss = F.cross_entropy(logits, torch.tensor([int(labels[i])], device=device))
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            scheduler.step()
            ran = epoch + 1
            last = float(np.mean(losses))
            if use_val:
                val = mean_loss(model, bags, labels, val_idx)
                if val < best_val:
                    best_val, stale = val, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    stale += 1
                if ran >= min_epochs and stale >= patience:
                    break
        if use_val:
            model.load_state_dict(best_state)
        print(f"[train_transfer] {label}{tag}: epochs={ran} train_loss={last:.4f} best_val={best_val:.4f}", flush=True)
        return {"epochs": ran, "last_train_loss": last, "best_val_loss": best_val}

    stats: dict = {}
    if head_only_epochs > 0:
        stats["head_only"] = run_epochs(list(model.classifier.parameters()), head_only_epochs, head_lr, False, " [head]")
    use_val = val_idx is not None and len(val_idx) > 0
    stats["full"] = run_epochs(list(model.parameters()), max_epochs, lr, use_val, "")
    return stats


class BagClassifier(nn.Module):
    def __init__(self, model: ABMIL) -> None:
        super().__init__()
        self.model = model

    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.model(bag.unsqueeze(0))
        return logits.squeeze(0)


class BagEmbedder(nn.Module):
    def __init__(self, model: ABMIL) -> None:
        super().__init__()
        self.model = model

    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        feats, _ = self.model.forward_features(bag.unsqueeze(0))
        return feats.squeeze(0)


def export(module: nn.Module, path: Path, feature_dim: int) -> None:
    module = copy.deepcopy(module).cpu().eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        traced = torch.jit.trace(module, torch.randn(37, feature_dim), check_trace=False)
        probe = torch.randn(53, feature_dim)
        if not torch.allclose(traced(probe), module(probe), atol=1e-5, rtol=1e-4):
            raise RuntimeError(f"traced module disagrees with eager module for {path}")
    traced.save(str(path))


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/synthetic_mil_v2")
    ap.add_argument("--output-root", default="outputs")
    ap.add_argument("--method-name", default="supervised_pretrained")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--embed-dim", type=int, default=512)
    ap.add_argument("--attn-dim", type=int, default=384)
    ap.add_argument("--source-max-epochs", type=int, default=20)
    ap.add_argument("--source-min-epochs", type=int, default=10)
    ap.add_argument("--source-patience", type=int, default=5)
    ap.add_argument("--target-max-epochs", type=int, default=20)
    ap.add_argument("--target-min-epochs", type=int, default=10)
    ap.add_argument("--target-patience", type=int, default=5)
    ap.add_argument("--fewshot-epochs", type=int, default=10)
    ap.add_argument("--head-only-epochs", type=int, default=0, help="variant: train the new head alone first (LP-FT)")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--no-source-pretraining", action="store_true", help="ablation: skip source training")
    ap.add_argument("--with-baselines", action="store_true", help="also train the paper's comparison rows")
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    t0 = time.time()
    data = load_public(args.data_root)
    D = data["feature_dim"]

    def to_device(bags: list[np.ndarray]) -> list[torch.Tensor]:
        return [torch.from_numpy(b).to(device) for b in bags]

    source = data["source"]
    source_bags = to_device(source["bags"])
    tasks = {
        group: {name: dict(entry, tbags=to_device(entry["bags"])) for name, entry in data[group].items()}
        for group in ("finetune", "fewshot")
    }
    print(f"[train_transfer] data loaded D={D} source={len(source_bags)} device={device}", flush=True)

    out_root = Path(args.output_root)
    log: dict = {"args": vars(args), "device": str(device)}

    # ---- 1. supervised source pretraining -------------------------------------
    seed_everything(derived_seed(args.seed, "source"))
    source_model = ABMIL(**model_kwargs(D, source["n_classes"], args)).to(device)
    if args.no_source_pretraining:
        log["source"] = "skipped"
    else:
        tr = np.flatnonzero(source["split"] == 0)
        va = np.flatnonzero(source["split"] == 1)
        log["source"] = train_model(
            source_model, source_bags, source["labels"], tr, va,
            max_epochs=args.source_max_epochs, min_epochs=args.source_min_epochs, patience=args.source_patience,
            lr=args.lr, weight_decay=args.weight_decay, label="source_pretrain",
        )
        source_model.eval()
        with torch.no_grad():
            pred = [int(source_model(source_bags[i].unsqueeze(0))[0].argmax()) for i in va]
        log["source_val_accuracy"] = float(np.mean(np.array(pred) == source["labels"][va]))
        print(f"[train_transfer] source val accuracy {log['source_val_accuracy']:.3f}", flush=True)

    def target_run(group: str, name: str, entry: dict, mode: str, run_tag: str) -> ABMIL:
        seed_everything(derived_seed(args.seed, run_tag, group, name))
        model = ABMIL(**model_kwargs(D, entry["n_classes"], args)).to(device)
        if mode in ("transfer", "reset_attention"):
            transfer_backbone(source_model, model)
        if mode == "reset_attention":
            model.reset_attention()
        tr = np.flatnonzero(entry["split"] == 0)
        if group == "finetune":
            va = np.flatnonzero(entry["split"] == 1)
            stats = train_model(
                model, entry["tbags"], entry["labels"], tr, va,
                max_epochs=args.target_max_epochs, min_epochs=args.target_min_epochs, patience=args.target_patience,
                lr=args.lr, weight_decay=args.weight_decay,
                head_only_epochs=args.head_only_epochs if mode == "transfer" else 0, head_lr=args.head_lr,
                label=f"{run_tag}/{name}",
            )
        else:
            stats = train_model(
                model, entry["tbags"], entry["labels"], tr, None,
                max_epochs=args.fewshot_epochs, min_epochs=args.fewshot_epochs, patience=args.fewshot_epochs,
                lr=args.lr, weight_decay=args.weight_decay,
                head_only_epochs=args.head_only_epochs if mode == "transfer" else 0, head_lr=args.head_lr,
                label=f"{run_tag}/{name}",
            )
        log.setdefault("targets", {}).setdefault(run_tag, {})[name] = stats
        return model

    # ---- 2-4. the method's submission ------------------------------------------
    if not args.baselines_only:
        method_dir = out_root / args.method_name
        if method_dir.exists():
            shutil.rmtree(method_dir)
        export(BagEmbedder(source_model), method_dir / "embedder.pt", D)
        for group in ("finetune", "fewshot"):
            for name, entry in tasks[group].items():
                model = target_run(group, name, entry, "transfer", "transfer")
                export(BagClassifier(model), method_dir / group / f"{name}.pt", D)
        log["param_count_per_target_model"] = count_params(ABMIL(**model_kwargs(D, 2, args)))
        log["elapsed_sec"] = time.time() - t0
        (method_dir / "train_log.json").write_text(json.dumps(log, indent=2, default=str) + "\n")
        print(f"[train_transfer] wrote submission {method_dir} in {log['elapsed_sec']:.0f}s", flush=True)

    # ---- comparison rows (fixed by eval/ once frozen) -------------------------
    if args.with_baselines or args.baselines_only:
        base_root = out_root / "_baselines"
        for name in ("random_init", "reset_attention", "knn_random_features"):
            if (base_root / name).exists():
                shutil.rmtree(base_root / name)
        seed_everything(derived_seed(args.seed, "random_embedder"))
        random_embedder = ABMIL(**model_kwargs(D, source["n_classes"], args))
        export(BagEmbedder(random_embedder), base_root / "knn_random_features" / "embedder.pt", D)
        for group in ("finetune", "fewshot"):
            for name, entry in tasks[group].items():
                model = target_run(group, name, entry, "random_init", "random_init")
                export(BagClassifier(model), base_root / "random_init" / group / f"{name}.pt", D)
        for name, entry in tasks["finetune"].items():
            model = target_run("finetune", name, entry, "reset_attention", "reset_attention")
            export(BagClassifier(model), base_root / "reset_attention" / "finetune" / f"{name}.pt", D)
        print(f"[train_transfer] wrote baselines under {base_root} ({time.time() - t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
