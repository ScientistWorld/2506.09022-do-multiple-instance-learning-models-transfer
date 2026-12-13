#!/usr/bin/env python3
"""Run the gym's reference trainer (method/train_transfer.py) with one
controlled change, the way an agent would edit method/.

Flags handled here (everything else is passed through to train_transfer):
  --no-source-pretraining  skip supervised source training: the "transferred"
                           model and the frozen KNN features then come from a
                           randomly initialised source model (key idea removed)
  --min-epochs / --patience  early-stopping schedule (reference: 4 / 4)
  --embed-dim / --attn-dim   ABMIL width (reference: 512 / 128)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import method.train_transfer as tt  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-source-pretraining", action="store_true")
    p.add_argument("--min-epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--embed-dim", type=int, default=None)
    p.add_argument("--attn-dim", type=int, default=None)
    args, rest = p.parse_known_args()

    orig_train = tt.train_model

    def patched_train(model, *a, **kw):
        if args.no_source_pretraining and kw.get("label") == "source_pretrain":
            print("[train_variant] skipping supervised source pretraining", flush=True)
            device = kw["device"] if "device" in kw else a[7]
            model.to(device)  # train_model normally moves the model; keep that side effect
            return {"best_val_loss": -1.0, "epochs_ran": 0, "last_train_loss": -1.0}
        if args.min_epochs is not None:
            kw["min_epochs"] = args.min_epochs
        if args.patience is not None:
            kw["patience"] = args.patience
        return orig_train(model, *a, **kw)

    tt.train_model = patched_train

    if args.embed_dim is not None or args.attn_dim is not None:
        orig_kwargs = tt.model_kwargs

        def patched_kwargs(feature_dim, classes):
            kw = orig_kwargs(feature_dim, classes)
            if args.embed_dim is not None:
                kw["embed_dim"] = args.embed_dim
            if args.attn_dim is not None:
                kw["attn_dim"] = args.attn_dim
            return kw

        tt.model_kwargs = patched_kwargs

    print(f"[train_variant] variant={vars(args)} passthrough={rest}", flush=True)
    sys.argv = [sys.argv[0]] + rest
    tt.main()


if __name__ == "__main__":
    main()
