#!/usr/bin/env python3
"""GYM-PRIVATE generative world for the slide-bag transfer benchmark.

Everything that can regenerate the hidden test answers lives here: the secret
world seed, the task definitions and the bag sampler. The public data under
``data/synthetic_mil_v2/`` is written from this file once by
``eval/test/build_public.py`` and committed; the hidden test bags and labels
are regenerated in memory by ``eval/test/evaluate.py`` at test time and are
never written to disk.

World structure (a stand-in for pre-extracted pathology patch features):
  * every slide is a bag of 24-48 patch feature vectors (64-d);
  * most patches are background tissue: a bag-specific mixture of shared
    background tissue types plus an organ context component;
  * a small, variable fraction of patches (4-12 %) is tumour: organ context +
    a generic tumour component shared by every organ + a cancer-type
    prototype (+ a biomarker shift for biomarker tasks);
  * Gaussian patch noise and a per-slide stain offset.
The source task is a 24-class "pancancer" subtyping task over six organs.
Target tasks are new tasks: subtype splits in source organs, subtypes of
organs never seen in the source task, and subtle biomarker shifts.
"""

from __future__ import annotations

import hashlib
import zlib

import numpy as np

WORLD_SEED = 7390114261  # secret: regenerates every hidden answer
FEATURE_DIM = 64
N_SOURCE_ORGANS = 6
TYPES_PER_ORGAN = 4
N_BACKGROUND = 24
BG_PER_ORGAN = 10

BASE_CONFIG = {
    "sigma": 1.0,      # patch noise
    "tau": 0.3,        # per-slide stain offset
    "a_bg": 2.0,       # background tissue amplitude
    "a_org": 1.0,      # organ context amplitude
    "a_tum": 2.5,      # generic tumour amplitude
    "a_type": 1.6,     # cancer-type prototype amplitude (x signal)
    "a_bio": 1.1,      # biomarker shift amplitude (x signal)
    "signal": 1.0,
    "hetero": 0.2,     # fraction of tumour patches of another type
    "n_min": 24,
    "n_max": 48,
    "f_min": 0.04,     # tumour fraction range
    "f_max": 0.12,
    "dir_alpha": 0.5,  # Dirichlet concentration of background mixtures
}

# Difficulty variants used once to calibrate the benchmark (redteam/v2/
# calibrate.sh); ACTIVE_CONFIG is the one the public data and the hidden test
# are built from. ("s100", the first attempt, left every task at chance.)
CONFIGS = {
    "s100": {"signal": 1.0},
    "s150": {"signal": 1.5, "a_tum": 3.0},
    "s200": {"signal": 2.0, "a_tum": 3.0},
    "s250": {"signal": 2.5, "a_tum": 3.0},
    "s300": {"signal": 3.0, "a_tum": 3.0},
    "s200f": {"signal": 2.0, "a_tum": 3.0, "f_min": 0.06, "f_max": 0.16},
}
ACTIVE_CONFIG = "s200"

# ---------------------------------------------------------------------------
# Task lists. "h" tasks are scored by the hidden test, "d" tasks by the
# visible train-side evaluator. Both groups follow the same recipe.
# kinds: seen_sub / unseen_sub (binary subtype split), unseen_sub3 (3-class),
#        seen_bio / unseen_bio (binary biomarker). "seen" = organ and cancer
#        types occur in the source task.
# ---------------------------------------------------------------------------
FINETUNE_HIDDEN = [
    ("finetune_h01", "seen_sub"),
    ("finetune_h02", "seen_sub"),
    ("finetune_h03", "unseen_sub"),
    ("finetune_h04", "unseen_sub3"),
    ("finetune_h05", "seen_bio"),
    ("finetune_h06", "seen_bio"),
    ("finetune_h07", "unseen_bio"),
    ("finetune_h08", "unseen_bio"),
]
FINETUNE_DEV = [
    ("finetune_d01", "seen_sub"),
    ("finetune_d02", "unseen_sub"),
    ("finetune_d03", "unseen_sub3"),
    ("finetune_d04", "seen_bio"),
    ("finetune_d05", "unseen_bio"),
    ("finetune_d06", "seen_bio"),
]
# Few-shot tasks are cheap (8 labelled bags each), so the hidden test uses many
# of them: with 8 tasks the reference's few-shot score varied by ~0.03 AUROC
# across training seeds.
FEWSHOT_HIDDEN = [
    ("fewshot_h01", "seen_sub"),
    ("fewshot_h02", "unseen_sub"),
    ("fewshot_h03", "seen_bio"),
    ("fewshot_h04", "unseen_bio"),
    ("fewshot_h05", "seen_sub"),
    ("fewshot_h06", "unseen_sub"),
    ("fewshot_h07", "seen_bio"),
    ("fewshot_h08", "unseen_bio"),
    ("fewshot_h09", "seen_sub"),
    ("fewshot_h10", "unseen_sub"),
    ("fewshot_h11", "seen_bio"),
    ("fewshot_h12", "unseen_bio"),
    ("fewshot_h13", "seen_sub"),
    ("fewshot_h14", "unseen_sub"),
    ("fewshot_h15", "seen_bio"),
    ("fewshot_h16", "unseen_bio"),
    ("fewshot_h17", "seen_sub"),
    ("fewshot_h18", "unseen_sub"),
    ("fewshot_h19", "seen_bio"),
    ("fewshot_h20", "unseen_bio"),
    ("fewshot_h21", "seen_sub"),
    ("fewshot_h22", "unseen_sub"),
    ("fewshot_h23", "seen_bio"),
    ("fewshot_h24", "unseen_bio"),
    ("fewshot_h25", "seen_sub"),
    ("fewshot_h26", "unseen_sub"),
    ("fewshot_h27", "seen_bio"),
    ("fewshot_h28", "unseen_bio"),
    ("fewshot_h29", "seen_sub"),
    ("fewshot_h30", "unseen_sub"),
    ("fewshot_h31", "seen_bio"),
    ("fewshot_h32", "unseen_bio"),
]
FEWSHOT_DEV = [
    ("fewshot_d01", "seen_sub"),
    ("fewshot_d02", "unseen_sub"),
    ("fewshot_d03", "seen_bio"),
    ("fewshot_d04", "unseen_bio"),
    ("fewshot_d05", "seen_sub"),
    ("fewshot_d06", "unseen_sub"),
    ("fewshot_d07", "seen_bio"),
    ("fewshot_d08", "unseen_bio"),
    ("fewshot_d09", "seen_sub"),
    ("fewshot_d10", "unseen_sub"),
    ("fewshot_d11", "seen_bio"),
    ("fewshot_d12", "unseen_bio"),
]
PROBE_HIDDEN = [
    ("probe_h01", "seen_sub"),
    ("probe_h02", "seen_sub"),
    ("probe_h03", "unseen_sub"),
    ("probe_h04", "unseen_sub"),
    ("probe_h05", "seen_bio"),
    ("probe_h06", "seen_bio"),
    ("probe_h07", "unseen_bio"),
    ("probe_h08", "unseen_bio"),
]
PROBE_DEV = [
    ("probe_d01", "seen_sub"),
    ("probe_d02", "unseen_sub"),
    ("probe_d03", "seen_bio"),
    ("probe_d04", "unseen_bio"),
]

# bags per class
SOURCE_PER_CLASS = {"train": 40, "val": 10}
FINETUNE_PER_CLASS = {"train": 40, "val": 16, "dev": 80}
FEWSHOT_PER_CLASS = {"train": 4, "dev": 50}
PROBE_DEV_PER_CLASS = {"knn_train": 60, "knn_test": 60}
HIDDEN_TEST_PER_CLASS = {2: 300, 3: 200}
FEWSHOT_HIDDEN_PER_CLASS = 200
PROBE_HIDDEN_PER_CLASS = {"knn_train": 125, "knn_test": 125}

SPLIT_CODES = {"train": 0, "val": 1, "dev": 2, "knn_train": 0, "knn_test": 1, "test": 3}
STREAM_WORLD, STREAM_TASK, STREAM_PUBLIC, STREAM_HIDDEN = 0, 1, 2, 3


def _crc(name: str) -> int:
    return int(zlib.crc32(name.encode("utf-8")))


def _unit(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.standard_normal((n, FEATURE_DIM))
    return v / np.sqrt((v * v).sum(axis=1, keepdims=True))


def n_classes_for(kind: str) -> int:
    return 3 if kind == "unseen_sub3" else 2


class World:
    def __init__(self, config: str | None = None) -> None:
        name = config or ACTIVE_CONFIG
        cfg = dict(BASE_CONFIG)
        cfg.update(CONFIGS[name])
        self.config_name = name
        self.cfg = cfg
        self.a_type = cfg["a_type"] * cfg["signal"]
        self.a_bio = cfg["a_bio"] * cfg["signal"]
        rng = np.random.default_rng([WORLD_SEED, STREAM_WORLD])
        self.tumor = _unit(rng, 1)[0]
        self.organs = _unit(rng, N_SOURCE_ORGANS)
        self.backgrounds = _unit(rng, N_BACKGROUND)
        self.organ_bg = np.stack(
            [rng.choice(N_BACKGROUND, BG_PER_ORGAN, replace=False) for _ in range(N_SOURCE_ORGANS)]
        )
        self.types = _unit(rng, N_SOURCE_ORGANS * TYPES_PER_ORGAN).reshape(
            N_SOURCE_ORGANS, TYPES_PER_ORGAN, FEATURE_DIM
        )

    # -- task definitions ---------------------------------------------------
    def task(self, name: str, kind: str) -> dict:
        rng = np.random.default_rng([WORLD_SEED, STREAM_TASK, _crc(name)])
        if kind.startswith("seen"):
            organ = int(rng.integers(N_SOURCE_ORGANS))
            ctx, bg_ids, type_vecs = self.organs[organ], self.organ_bg[organ], self.types[organ]
        else:
            ctx = _unit(rng, 1)[0]
            bg_ids = rng.choice(N_BACKGROUND, BG_PER_ORGAN, replace=False)
            type_vecs = _unit(rng, 6 if kind == "unseen_sub3" else 4)
        spec = {
            "name": name,
            "kind": kind,
            "n_classes": n_classes_for(kind),
            "ctx": ctx,
            "bg_ids": np.asarray(bg_ids),
            "type_vecs": type_vecs,
            "class_types": None,
            "bio": None,
        }
        if kind in ("seen_sub", "unseen_sub"):
            perm = rng.permutation(4)
            spec["class_types"] = [perm[:2], perm[2:]]
        elif kind == "unseen_sub3":
            spec["class_types"] = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])]
        elif kind in ("seen_bio", "unseen_bio"):
            spec["bio"] = _unit(rng, 1)[0]
        else:
            raise ValueError(kind)
        return spec

    def source_spec(self, organ: int) -> dict:
        return {
            "name": f"source_organ{organ}",
            "kind": "source",
            "n_classes": N_SOURCE_ORGANS * TYPES_PER_ORGAN,
            "ctx": self.organs[organ],
            "bg_ids": self.organ_bg[organ],
            "type_vecs": self.types[organ],
            "class_types": None,
            "bio": None,
        }

    # -- bag sampler ----------------------------------------------------------
    def sample_bag(self, spec: dict, label: int, rng: np.random.Generator, source_type: int | None = None) -> np.ndarray:
        c = self.cfg
        n = int(rng.integers(c["n_min"], c["n_max"] + 1))
        frac = float(rng.uniform(c["f_min"], c["f_max"]))
        n_tumor = max(1, int(round(frac * n)))
        bg_ids = spec["bg_ids"]
        weights = rng.dirichlet(np.full(len(bg_ids), c["dir_alpha"]))
        weights = weights / weights.sum()
        bg = rng.choice(bg_ids, size=n, p=weights)
        x = c["a_bg"] * self.backgrounds[bg] + c["a_org"] * spec["ctx"][None, :]
        tumor_idx = rng.choice(n, size=n_tumor, replace=False)
        n_types = len(spec["type_vecs"])
        if source_type is not None:
            primary = int(source_type)
        elif spec["class_types"] is not None:
            primary = int(rng.choice(spec["class_types"][label]))
        else:
            primary = int(rng.integers(n_types))
        other = rng.integers(n_types, size=n_tumor)
        type_ids = np.where(rng.random(n_tumor) < c["hetero"], other, primary)
        tumor = (
            c["a_org"] * spec["ctx"][None, :]
            + c["a_tum"] * self.tumor[None, :]
            + self.a_type * spec["type_vecs"][type_ids]
        )
        if spec["bio"] is not None and label == 1:
            tumor = tumor + self.a_bio * spec["bio"][None, :]
        x[tumor_idx] = tumor
        x = x + rng.normal(scale=c["sigma"], size=(n, FEATURE_DIM))
        x = x + rng.normal(scale=c["tau"], size=(1, FEATURE_DIM))
        # Public data is stored in float16; hidden bags get the same rounding.
        return x.astype(np.float16)

    def sample_split(self, spec: dict, per_class: int, stream: int, split: str) -> tuple[list[np.ndarray], np.ndarray]:
        rng = np.random.default_rng([WORLD_SEED, stream, _crc(spec["name"]), SPLIT_CODES[split]])
        labels = np.repeat(np.arange(spec["n_classes"]), per_class)
        rng.shuffle(labels)
        bags = [self.sample_bag(spec, int(y), rng) for y in labels]
        return bags, labels.astype(np.int64)

    def sample_source(self) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        bags: list[np.ndarray] = []
        labels: list[int] = []
        splits: list[int] = []
        for split, per_class in SOURCE_PER_CLASS.items():
            rng = np.random.default_rng([WORLD_SEED, STREAM_PUBLIC, _crc("source"), SPLIT_CODES[split]])
            ys = np.repeat(np.arange(N_SOURCE_ORGANS * TYPES_PER_ORGAN), per_class)
            rng.shuffle(ys)
            for y in ys:
                organ, t = divmod(int(y), TYPES_PER_ORGAN)
                bags.append(self.sample_bag(self.source_spec(organ), int(y), rng, source_type=t))
                labels.append(int(y))
                splits.append(SPLIT_CODES[split])
        return bags, np.asarray(labels, dtype=np.int64), np.asarray(splits, dtype=np.int64)


def _as_float32(bags: list[np.ndarray]) -> list[np.ndarray]:
    return [np.ascontiguousarray(b, dtype=np.float32) for b in bags]


def hidden_sets(config: str | None = None) -> dict:
    """Hidden test inputs and answers, built in memory only."""
    world = World(config)
    out: dict = {"config": world.config_name, "finetune": {}, "fewshot": {}, "probes": {}}
    for group, tasks in (("finetune", FINETUNE_HIDDEN), ("fewshot", FEWSHOT_HIDDEN)):
        for name, kind in tasks:
            spec = world.task(name, kind)
            per_class = FEWSHOT_HIDDEN_PER_CLASS if group == "fewshot" else HIDDEN_TEST_PER_CLASS[spec["n_classes"]]
            bags, labels = world.sample_split(spec, per_class, STREAM_HIDDEN, "test")
            out[group][name] = {"bags": _as_float32(bags), "labels": labels, "n_classes": spec["n_classes"]}
    for name, kind in PROBE_HIDDEN:
        spec = world.task(name, kind)
        tr_bags, tr_y = world.sample_split(spec, PROBE_HIDDEN_PER_CLASS["knn_train"], STREAM_HIDDEN, "knn_train")
        te_bags, te_y = world.sample_split(spec, PROBE_HIDDEN_PER_CLASS["knn_test"], STREAM_HIDDEN, "knn_test")
        out["probes"][name] = {
            "train_bags": _as_float32(tr_bags),
            "train_labels": tr_y,
            "test_bags": _as_float32(te_bags),
            "test_labels": te_y,
            "n_classes": spec["n_classes"],
        }
    return out


def hidden_checksum(sets: dict) -> dict:
    """Fingerprint of the hidden sets (labels and bag sizes exactly, values coarsely)."""
    h = hashlib.sha256()
    total = 0.0
    for group in ("finetune", "fewshot"):
        for name in sorted(sets[group]):
            entry = sets[group][name]
            h.update(name.encode())
            h.update(entry["labels"].tobytes())
            h.update(np.array([len(b) for b in entry["bags"]], dtype=np.int64).tobytes())
            total += float(sum(np.abs(b).sum(dtype=np.float64) for b in entry["bags"]))
    for name in sorted(sets["probes"]):
        entry = sets["probes"][name]
        h.update(name.encode())
        for key in ("train_labels", "test_labels"):
            h.update(entry[key].tobytes())
        for key in ("train_bags", "test_bags"):
            h.update(np.array([len(b) for b in entry[key]], dtype=np.int64).tobytes())
            total += float(sum(np.abs(b).sum(dtype=np.float64) for b in entry[key]))
    return {"sha256_labels_sizes": h.hexdigest(), "abs_sum": total}
