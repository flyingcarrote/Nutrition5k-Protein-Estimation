"""P4 · M0 baselines (proposal §6.3).

    M0a  mean predictor: always predicts the train mean of each nutrient       -> B_M0a_mean_s0
    M0b  kNN retrieval on DINOv2 CLS features (P1's cache, 768-d): cosine similarity to kept
         v1 TRAIN dishes, prediction = similarity-weighted mean of the k neighbours' nutrients.
         k in {1,3,5,10,20} is chosen on validation protein MAE.                -> B_M0b_dinov2-knn_s0

Both are deterministic, so only seed 0 is written. Also writes the neighbour list for a few test
dishes (results/B/P4/knn_examples.csv) so the slide can show "which training plates it looks like".

    python scripts/run_m0.py --manifest ../P1/n5k/processed/manifest_v1.csv \
        --features ../P1/n5k/features/dinov2_vitb14_cls.npz --out results/B
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.metrics import NUTR, load_truth, load_manifest, metrics, write_pred  # noqa: E402


def load_feats(path, ids):
    z = np.load(path)
    ix = pd.Series(np.arange(len(z["ids"])), index=[str(i) for i in z["ids"]])
    miss = [i for i in ids if i not in ix.index]
    if miss:
        raise KeyError(f"{len(miss)} dishes missing from {path}, e.g. {miss[:3]}")
    f = z["feats"][ix.loc[ids].to_numpy()].astype(np.float32)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def knn_predict(q, base, ybase, k):
    sim = q @ base.T
    nn = np.argsort(-sim, axis=1)[:, :k]
    s = np.take_along_axis(sim, nn, 1).clip(min=1e-6)
    w = s / s.sum(1, keepdims=True)
    return (w[:, :, None] * ybase[nn]).sum(1), nn, s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--features", required=True, help="dinov2_vitb14_cls.npz (ids, feats)")
    ap.add_argument("--out", default="results/B")
    ap.add_argument("--ks", default="1,3,5,10,20")
    a = ap.parse_args(argv)
    out = Path(a.out); (out / "P4").mkdir(parents=True, exist_ok=True)

    df = load_manifest(a.manifest)
    T = {s: load_truth(df, s) for s in ("train", "val", "test")}
    Y = {s: T[s][list(NUTR)].to_numpy(float) for s in T}
    summary = {}

    # ---- M0a
    mean = Y["train"].mean(0)
    for s in ("val", "test"):
        p = np.repeat(mean[None], len(Y[s]), 0)
        write_pred(T[s].index, p, out / f"B_M0a_mean_s0_{s}_pred.csv")
        summary.setdefault("M0a", {})[s] = metrics(p, Y[s])

    # ---- M0b
    F = {s: load_feats(a.features, T[s].index.tolist()) for s in T}
    ks = [int(k) for k in a.ks.split(",")]
    sweep = {}
    for k in ks:
        p, _, _ = knn_predict(F["val"], F["train"], Y["train"], k)
        sweep[k] = metrics(p, Y["val"])["protein_MAE"]
    best_k = min(sweep, key=sweep.get)
    print("M0b val protein MAE by k:", {k: round(v, 2) for k, v in sweep.items()}, "-> k =", best_k)
    for s in ("val", "test"):
        p, nn, sim = knn_predict(F[s], F["train"], Y["train"], best_k)
        write_pred(T[s].index, p, out / f"B_M0b_dinov2-knn_s0_{s}_pred.csv")
        summary.setdefault("M0b", {})[s] = metrics(p, Y[s])
        if s == "test":
            train_ids = np.array(T["train"].index)
            rows = []
            for i in range(len(p)):
                rows.append({"dish_id": T[s].index[i], "true_protein": Y[s][i, 4], "pred_protein": p[i, 4],
                             "neighbours": ";".join(train_ids[nn[i]]),
                             "neighbour_protein": ";".join(f"{v:.1f}" for v in Y["train"][nn[i], 4]),
                             "similarity": ";".join(f"{v:.3f}" for v in sim[i])})
            pd.DataFrame(rows).to_csv(out / "P4" / "knn_neighbours_test.csv", index=False)
    summary["M0b"]["k_sweep_val_protein_MAE"] = sweep
    summary["M0b"]["k"] = best_k
    (out / "P4" / "M0_summary.json").write_text(json.dumps(summary, indent=1))
    for m in ("M0a", "M0b"):
        print(f"{m}: val protein PMAE {summary[m]['val']['protein_PMAE']:.1f}% | "
              f"test protein PMAE {summary[m]['test']['protein_PMAE']:.1f}% "
              f"(MAE {summary[m]['test']['protein_MAE']:.2f} g)")


if __name__ == "__main__":
    main()
