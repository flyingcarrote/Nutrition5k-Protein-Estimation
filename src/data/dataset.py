"""Unified Nutrition5k Dataset (proposal §9.2). Owner: P1. Everyone reads data ONLY through this class.

    from src.data.dataset import Nutrition5kDataset
    ds = Nutrition5kDataset(manifest="n5k/processed/manifest.csv", split="train",
                            modalities=("rgb", "depth"), with_ingredients=True, augment=True)
    s = ds[0]   # {"dish_id", "rgb": [3,224,224], "depth": [1,224,224], "targets": [5], "ingr": [30]}

Rules baked in (do not re-implement elsewhere):
  * only rows with keep == 1 (pass keep_only=False to see flagged/dropped rows, e.g. for P5)
  * D6: resize to 224x224, never crop
  * D7: only h/v flip, 90-degree rotation (shared by RGB and depth) and mild colour jitter (RGB only)
  * targets are raw grams/kcal unless normalize_targets=True (train mean/std from manifest_meta.json, §6.4);
    use ds.denormalize(pred) before writing D9 CSVs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:          # lets the numpy core be used / tested without torch
    torch = None
    _TorchDataset = object

try:
    from . import depth as depth_lib
except ImportError:
    import depth as depth_lib  # type: ignore

NUTR = ("calories", "mass", "fat", "carb", "protein")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
MODALITIES = ("rgb", "depth", "pdepth")
MANIFEST_VERSION_SUPPORTED = ("manifest_v0", "manifest_v1")


def load_manifest(manifest):
    """Return (dataframe indexed by dish_id, meta dict). meta comes from manifest_meta.json next to the CSV."""
    manifest = Path(manifest)
    df = pd.read_csv(manifest, dtype={"dish_id": str}).set_index("dish_id")
    meta_path = manifest.with_name("manifest_meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return df, meta


class Nutrition5kDataset(_TorchDataset):
    def __init__(self, manifest="n5k/processed/manifest.csv", split="train", modalities=("rgb",),
                 targets=NUTR, with_ingredients=False, augment=False, *, split_col="split",
                 keep_only=True, normalize_targets=False, data_root=None, image_size=224,
                 color_jitter=0.1, pseudo_depth_dir=None, seed=None):
        df, meta = load_manifest(manifest)
        self.meta = meta
        bad = set(modalities) - set(MODALITIES)
        if bad:
            raise ValueError(f"unknown modalities {bad}; choose from {MODALITIES}")
        if "rgb" not in modalities and not modalities:
            raise ValueError("need at least one modality")
        splits = [split] if isinstance(split, str) else list(split)
        if split_col not in df:
            raise KeyError(f"{split_col!r} not in manifest (use 'split' or 'split_random')")
        sel = df[split_col].isin(splits)
        if keep_only:
            sel &= df["keep"] == 1
        self.df = df[sel].copy()
        if self.df.empty:
            raise ValueError(f"no rows for split={splits} ({split_col}, keep_only={keep_only})")

        mdir = Path(manifest).resolve().parent
        self.root = Path(data_root) if data_root else (mdir / meta.get("data_root", "..")).resolve()
        pd_dir = pseudo_depth_dir or meta.get("pseudo_depth_dir", "pseudo_depth")
        self.pseudo_depth_dir = Path(pd_dir) if Path(pd_dir).is_absolute() else self.root / pd_dir

        self.ids = self.df.index.tolist()
        self.modalities = tuple(modalities)
        self.targets = tuple(targets)
        self.with_ingredients = with_ingredients
        self.augment = augment
        self.image_size = image_size
        self.color_jitter = color_jitter
        self.rng = np.random.default_rng(seed)

        self.ingr_columns = meta.get("ingr_columns") or [c for c in df.columns if c.startswith("ingr_top30_")]
        self.ingredient_names = [c.replace("ingr_top30_", "") for c in self.ingr_columns]

        ts = meta.get("target_stats", {})
        if normalize_targets and not ts:
            raise ValueError("normalize_targets=True needs target_stats in manifest_meta.json")
        self.normalize_targets = normalize_targets
        self.target_mean = np.array([ts.get(t, {}).get("mean", 0.0) for t in self.targets], np.float32)
        self.target_std = np.array([ts.get(t, {}).get("std", 1.0) for t in self.targets], np.float32)
        self._Y = self.df[list(self.targets)].to_numpy(np.float32)
        self._I = self.df[self.ingr_columns].to_numpy(np.float32) if with_ingredients else None

    # ------------------------------------------------------------------ helpers
    def __len__(self):
        return len(self.ids)

    def _path(self, p):
        return self.root / p

    def _load_rgb(self, row):
        with Image.open(self._path(row["rgb_path"])) as im:
            im = im.convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
            return np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0         # [3,H,W] in [0,1]

    def _load_depth(self, row):
        hp = row.get("height_path")
        if isinstance(hp, str) and hp and self._path(hp).exists():
            h = np.load(self._path(hp)).astype(np.float32)
            if h.shape != (self.image_size, self.image_size):
                h = depth_lib.resize_float(h, self.image_size)
        else:   # fallback: compute from raw (slower; run the notebook export once instead)
            h = depth_lib.height_map(depth_lib.read_depth_raw(self._path(row["depth_path"])), self.image_size)
        return h[None]

    def _load_pdepth(self, dish_id):
        p = self.pseudo_depth_dir / f"{dish_id}.npy"
        if not p.exists():
            raise FileNotFoundError(f"pseudo-depth missing: {p} (run scripts/run_pseudo_depth.py, P3)")
        a = np.load(p).astype(np.float32).squeeze()
        if a.shape != (self.image_size, self.image_size):
            a = depth_lib.resize_float(a, self.image_size)
        lo, hi = np.nanmin(a), np.nanmax(a)                                  # per-image min-max (§6.2)
        return ((a - lo) / (hi - lo) if hi > lo else np.zeros_like(a))[None]

    def _jitter(self, x):
        j = self.color_jitter
        b, c, s = (1 + self.rng.uniform(-j, j, 3)).astype(np.float32)
        x = x * b
        x = (x - x.mean()) * c + x.mean()
        gray = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])[None]
        x = (x - gray) * s + gray
        return np.clip(x, 0, 1)

    def _geometric(self, arrays):
        hflip, vflip, k = self.rng.random() < .5, self.rng.random() < .5, int(self.rng.integers(4))
        out = {}
        for key, a in arrays.items():
            if hflip: a = a[:, :, ::-1]
            if vflip: a = a[:, ::-1, :]
            if k: a = np.rot90(a, k, axes=(1, 2))
            out[key] = np.ascontiguousarray(a)
        return out

    # ------------------------------------------------------------------ core
    def get_numpy(self, i):
        dish_id = self.ids[i]
        row = self.df.loc[dish_id]
        x = {}
        if "rgb" in self.modalities:
            x["rgb"] = self._load_rgb(row)
        if "depth" in self.modalities:
            x["depth"] = self._load_depth(row)
        if "pdepth" in self.modalities:
            x["pdepth"] = self._load_pdepth(dish_id)
        if self.augment:
            x = self._geometric(x)
            if "rgb" in x and self.color_jitter:
                x["rgb"] = self._jitter(x["rgb"])
        if "rgb" in x:
            x["rgb"] = (x["rgb"] - IMAGENET_MEAN) / IMAGENET_STD
        y = self._Y[i]
        if self.normalize_targets:
            y = (y - self.target_mean) / self.target_std
        x["targets"] = y.astype(np.float32)
        if self.with_ingredients:
            x["ingr"] = self._I[i]
        x = {k: v.astype(np.float32) for k, v in x.items()}
        x["dish_id"] = dish_id
        return x

    def __getitem__(self, i):
        s = self.get_numpy(i)
        if torch is None:
            return s
        return {k: (v if k == "dish_id" else torch.from_numpy(v)) for k, v in s.items()}

    def denormalize(self, pred):
        """Undo target normalisation; accepts numpy array or tensor of shape [..., len(targets)]."""
        if not self.normalize_targets:
            return pred
        if torch is not None and isinstance(pred, torch.Tensor):
            return pred * torch.as_tensor(self.target_std, device=pred.device) + torch.as_tensor(self.target_mean, device=pred.device)
        return np.asarray(pred) * self.target_std + self.target_mean

    @property
    def pos_weight(self):
        """BCE pos_weight for Problem A (neg/pos per label, computed on this split)."""
        I = self.df[self.ingr_columns].to_numpy(np.float32)
        pos = I.sum(0).clip(min=1)
        return (len(I) - pos) / pos


def write_predictions(dish_ids, preds, path, columns=NUTR, header=True):
    """D9 format: dish_id,calories,mass,fat,carb,protein (raw units).
    The official compute_eval_statistics.py parses every line as numbers, so if it chokes on the
    header line, write a second copy with header=False for it (P3 checks this in week 1)."""
    preds = np.asarray(preds, dtype=np.float64)
    df = pd.DataFrame(preds, columns=list(columns))
    df.insert(0, "dish_id", list(dish_ids))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, header=header)
    return path


def write_groundtruth(manifest, split, path, split_col="split", header=False):
    """Ground-truth CSV for the official eval script (same column order as D9), keep == 1 rows only."""
    df, _ = load_manifest(manifest)
    df = df[(df[split_col] == split) & (df["keep"] == 1)]
    return write_predictions(df.index, df[list(NUTR)].to_numpy(), path, header=header)
