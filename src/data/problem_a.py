"""Shared v1 data contract and result storage for Problem A."""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd

from src.data.dataset import Nutrition5kDataset, write_predictions

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/manifest_v1.csv"
CACHE = ROOT / "data/features/dinov2_vitb14_cls.npz"
OUT = Path(os.environ.get("P2_RESULTS_DIR", ROOT / "results/A")).resolve()
FIG = OUT / "figures"
MODEL_NAMES = {"A1": "resnet50", "A2": "dinov2-lp", "A3": "clip-vitb16"}


def data(split, augment=False, seed=None):
    ds = Nutrition5kDataset(MANIFEST, split=split, with_ingredients=True,
                            modalities=("rgb",), augment=augment, seed=seed)
    vocab = pd.read_csv(MANIFEST.with_name("top30_vocab.csv")).sort_values("index")
    if ds.meta["version"] != "manifest_v1" or ds.ingr_columns != vocab.column.tolist():
        raise ValueError("Manifest and vocabulary disagree")
    if len(ds) != ds.meta["counts_keep"][split] or len(set(ds.ids)) != len(ds):
        raise ValueError(f"Invalid {split} IDs")
    return ds


def labels(ds):
    return ds.df[ds.ingr_columns].to_numpy(dtype=np.float32)


def aligned_features(ds):
    with np.load(CACHE) as archive:
        index = pd.Index(archive["ids"])
        loc = index.get_indexer(ds.ids)
        if not index.is_unique or (loc < 0).any():
            raise ValueError("Duplicate or missing feature IDs")
        features = archive["feats"][loc]
    if features.shape != (len(ds), 768) or not np.isfinite(features).all():
        raise ValueError("Invalid DINOv2 feature matrix")
    return features


def run_id(model, seed):
    return f"A_{model}_{MODEL_NAMES[model]}_s{seed}"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_probs(run, split, ds, p):
    if p.shape != (len(ds), len(ds.ingr_columns)) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError(f"Invalid probabilities for {run} {split}")
    path = OUT / f"{run}_{split}_probs.csv"
    temp = path.with_suffix(".tmp")
    write_predictions(ds.ids, p, temp, columns=ds.ingr_columns)
    temp.replace(path)
