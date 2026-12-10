"""P4 · metrics library for Problem B (proposal §6.4).  Pure numpy/pandas, no torch.

    from src.eval.metrics import load_truth, load_pred, metrics, bootstrap_ci, paired_bootstrap

PMAE (%) = MAE / mean(true) * 100, the same definition as the official compute_eval_statistics.py
(P3 checked that the two agree to the last digit).

Bootstrap resampling is done by **plate_group** (cluster bootstrap): the same plate was scanned
several times while food was added, so dishes of one plate are not independent. P2 used the same
scheme for Problem A.

For a model with several seeds, the statistic is the mean over seeds of the per-seed metric, and every
seed is evaluated on the same resampled dishes, so the interval reflects test-set noise around the
seed-averaged number reported in the tables.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

NUTR = ("calories", "mass", "fat", "carb", "protein")
RUN_RE = re.compile(r"^(?P<run>B_(?P<model>[^_]+)_(?P<inp>.+)_s(?P<seed>\d+))_(?P<split>val|test)_pred\.csv$")


# ----------------------------------------------------------------------------- loading
def load_manifest(manifest) -> pd.DataFrame:
    return pd.read_csv(manifest, dtype={"dish_id": str}).set_index("dish_id")


def load_truth(manifest, split: str, split_col: str = "split") -> pd.DataFrame:
    """Kept dishes of one split, with targets and the columns used for subgroups."""
    df = load_manifest(manifest) if not isinstance(manifest, pd.DataFrame) else manifest
    return df[(df[split_col] == split) & (df["keep"] == 1)].copy()


def load_pred(path) -> pd.DataFrame:
    """D9 CSV -> DataFrame indexed by dish_id (columns calories..protein)."""
    p = pd.read_csv(path, dtype={"dish_id": str})
    if "dish_id" not in p.columns:                     # header-less copy for the official script
        p = pd.read_csv(path, header=None, names=["dish_id", *NUTR], dtype={"dish_id": str})
    return p.set_index("dish_id")[list(NUTR)]


def find_runs(*dirs, exclude=("randsplit",)) -> pd.DataFrame:
    """Table of every *_val_pred.csv / *_test_pred.csv under the given folders (not recursive into ckpt/).
    Runs whose name contains a string in `exclude` are skipped (default: P3's random-split leakage run,
    which uses a different test set)."""
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob("B_*_pred.csv")):
            m = RUN_RE.match(f.name)
            if m and not any(x in f.name for x in exclude):
                rows.append({**m.groupdict(), "seed": int(m["seed"]), "path": str(f)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["config"] = "B_" + df["model"] + "_" + df["inp"]
    return df.drop_duplicates(["run", "split"], keep="last")


def align(pred: pd.DataFrame, truth: pd.DataFrame, strict: bool = True):
    """Return (pred array, true array) in truth order. strict: every true dish must have a prediction."""
    missing = truth.index.difference(pred.index)
    if len(missing) and strict:
        raise ValueError(f"{len(missing)} dishes have no prediction, e.g. {list(missing[:3])}")
    t = truth.loc[truth.index.intersection(pred.index)]
    return pred.loc[t.index, list(NUTR)].to_numpy(float), t[list(NUTR)].to_numpy(float), t


# ----------------------------------------------------------------------------- point metrics
def metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    out = {}
    for k, n in enumerate(NUTR):
        e = pred[:, k] - true[:, k]
        out[f"{n}_MAE"] = float(np.abs(e).mean())
        out[f"{n}_PMAE"] = float(100 * np.abs(e).mean() / true[:, k].mean())
        out[f"{n}_R2"] = float(1 - (e ** 2).sum() / ((true[:, k] - true[:, k].mean()) ** 2).sum())
        out[f"{n}_bias"] = float(e.mean())
    out["mean_PMAE"] = float(np.mean([out[f"{n}_PMAE"] for n in NUTR]))
    out["n"] = int(len(pred))
    return out


def pmae(pred, true, k=NUTR.index("protein")) -> float:
    return float(100 * np.abs(pred[:, k] - true[:, k]).mean() / true[:, k].mean())


# ----------------------------------------------------------------------------- bootstrap
def _cluster_index(groups: np.ndarray, B: int, rng) -> list[np.ndarray]:
    """B resamples of row indices, drawing whole groups with replacement."""
    codes, uniq = pd.factorize(groups)
    members = [np.flatnonzero(codes == g) for g in range(len(uniq))]
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(members), len(members))
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def _stat(preds: list[np.ndarray], true: np.ndarray, idx, k: int) -> float:
    t = true[idx, k]
    return float(np.mean([100 * np.abs(p[idx, k] - t).mean() / t.mean() for p in preds]))


def bootstrap_ci(preds, true, groups, nutrient="protein", B=1000, seed=0, alpha=0.05):
    """preds: list of [N,5] arrays (one per seed, same dish order as true). Returns (point, lo, hi) PMAE %."""
    k = NUTR.index(nutrient)
    rng = np.random.default_rng(seed)
    point = _stat(preds, true, np.arange(len(true)), k)
    boots = [_stat(preds, true, i, k) for i in _cluster_index(groups, B, rng)]
    return point, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_bootstrap(preds_a, preds_b, true, groups, nutrient="protein", B=1000, seed=0, alpha=0.05):
    """Difference PMAE(a) - PMAE(b) with the same resampled dishes for both models.
    Negative = a is better. Significant when the interval excludes 0."""
    k = NUTR.index(nutrient)
    rng = np.random.default_rng(seed)
    full = np.arange(len(true))
    point = _stat(preds_a, true, full, k) - _stat(preds_b, true, full, k)
    diffs = [_stat(preds_a, true, i, k) - _stat(preds_b, true, i, k) for i in _cluster_index(groups, B, rng)]
    lo, hi = float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))
    return {"diff": point, "lo": lo, "hi": hi, "significant": bool(hi < 0 or lo > 0),
            "p_a_not_better": float(np.mean(np.asarray(diffs) >= 0))}


# ----------------------------------------------------------------------------- per-config summary
def summarize_config(paths_by_seed: dict, truth: pd.DataFrame) -> dict:
    """Mean ± std over seeds of every metric for one config on one split."""
    per = []
    for s, p in sorted(paths_by_seed.items()):
        pr, tr, _ = align(load_pred(p), truth)
        per.append(metrics(pr, tr))
    keys = per[0].keys()
    out = {f"{k}": float(np.mean([m[k] for m in per])) for k in keys}
    out.update({f"{k}_std": float(np.std([m[k] for m in per], ddof=1)) if len(per) > 1 else 0.0 for k in keys})
    out["seeds"] = ",".join(str(s) for s in sorted(paths_by_seed))
    return out


def write_pred(dish_ids, pred: np.ndarray, path) -> Path:
    """D9 format (same as P1's write_predictions): dish_id,calories,mass,fat,carb,protein, raw units, header."""
    df = pd.DataFrame(np.clip(np.asarray(pred, float), 0, None), columns=list(NUTR))
    df.insert(0, "dish_id", list(dish_ids))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
