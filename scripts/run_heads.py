"""P4 · M5 / M6 on frozen visual features ("fast version", decided 2026-12-07 because of the deadline).

Visual features come from a frozen backbone; only a small head is trained (src/models/heads.py, numpy, CPU).

  feature set  (--feats)        where it comes from                                 input tag
  dinov2                        P1's DINOv2 ViT-B/14 CLS cache (768-d)               dinov2-frz
  rgb                           P3's trained M1 backbone, seed s (2048-d)            rgb-frz
  pdepth-late                   P3's trained M4 (RGB R50 + pseudo-depth R18, 2560-d) pdepth-late-frz
  rgbd-late                     P3's trained M3 (RGB R50 + sensor-depth R18, 2560-d) rgbd-late-frz
  (the P3 feature files are made on Colab by scripts/extract_p3_features.py: features/p3_<tag>_s<seed>.npz)

  model  head        ingredient input                                        run_id
  M6n    MLPHead     none  (control: same frozen features + head, no ingredients)  B_M6n_<tag>-frz_s<seed>
  M6b    MLPHead     30 predicted probabilities from P2's deployed A1 classifier  B_M6b_<tag>-frz_s<seed>
                     (train = 5-fold out-of-fold, val/test = seed-0 checkpoint)
  M6a    MLPHead     30 true labels from the manifest (oracle upper bound)         B_M6a_<tag>-frz_s<seed>
  M5     DecompHead  none                                                           B_M5_<tag>-frz_s<seed>

For P3 features, head seed s is trained on backbone seed s (3 independent replicates). For DINOv2
(one fixed feature set), seeds change only the head's initialisation / batches / dropout.

    python scripts/run_heads.py --feats dinov2 rgb pdepth-late rgbd-late --models M6n M6b M6a M5 \
        --manifest ../P1/n5k/processed/manifest_v1.csv --feat_dir features \
        --dinov2 ../P1/n5k/features/dinov2_vitb14_cls.npz --p2_results ../P2/results/A --out results/B
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.metrics import NUTR, load_manifest, load_truth, metrics, write_pred  # noqa: E402
from src.models.heads import DecompHead, MLPHead  # noqa: E402

P3_TAGS = {"rgb": "M1", "pdepth-late": "M4", "rgbd-late": "M3"}
HEAD_CFG = dict(hidden=128, dropout=0.5, lr=1e-3, wd=1e-2, epochs=300, batch=64, patience=30)
# chosen on DINOv2 features by validation protein MAE only (sweep: hidden {64,128,256,512} x dropout {.3,.5};
# M5 lambda {0,.5,1}); test was not looked at. Same settings for every feature set and model.


def load_npz(path, ids):
    z = np.load(path)
    ix = pd.Series(np.arange(len(z["ids"])), index=[str(i) for i in z["ids"]])
    miss = [i for i in ids if i not in ix.index]
    if miss:
        raise KeyError(f"{len(miss)} dishes missing from {path}, e.g. {miss[:3]}")
    return z["feats"][ix.loc[ids].to_numpy()].astype(np.float64)


def ingredient_inputs(kind, T, df, p2_results):
    cols = [c for c in df.columns if c.startswith("ingr_top30_")]
    meta_cols = json.loads((Path(p2_results).parents[1] / "n5k/processed/manifest_meta.json").read_text())["ingr_columns"] \
        if (Path(p2_results).parents[1] / "n5k/processed/manifest_meta.json").exists() else cols
    if kind == "oracle":
        return {s: T[s][meta_cols].to_numpy(np.float64) for s in T}
    run = json.loads((Path(p2_results) / "selection.json").read_text())["deployment_run"]
    out = {}
    for s in T:
        suffix = "train_oof" if s == "train" else s
        sc = pd.read_csv(Path(p2_results) / f"{run}_{suffix}_probs.csv", dtype={"dish_id": str}).set_index("dish_id")
        assert sc.columns.tolist() == list(meta_cols), "P2 probability columns are not in manifest_meta order"
        miss = T[s].index.difference(sc.index)
        assert not len(miss), f"{len(miss)} {s} dishes have no P2 probability"
        out[s] = sc.loc[T[s].index].to_numpy(np.float64)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", nargs="+", default=["dinov2"], choices=["dinov2", *P3_TAGS])
    ap.add_argument("--models", nargs="+", default=["M6n", "M6b", "M6a", "M5"], choices=["M6n", "M6b", "M6a", "M5"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dinov2", help="P1's dinov2_vitb14_cls.npz")
    ap.add_argument("--feat_dir", default="features", help="folder with p3_<tag>_s<seed>.npz")
    ap.add_argument("--p2_results", required=True, help="P2/results/A")
    ap.add_argument("--out", default="results/B")
    ap.add_argument("--lam", type=float, default=0.5, help="M5 density auxiliary loss weight")
    a = ap.parse_args(argv)
    out = Path(a.out); (out / "P4").mkdir(parents=True, exist_ok=True)

    df = load_manifest(a.manifest)
    T = {s: load_truth(df, s) for s in ("train", "val", "test")}
    Y = {s: T[s][list(NUTR)].to_numpy(np.float64) for s in T}
    ING = {k: ingredient_inputs(k, T, df, a.p2_results) for k in ("oracle", "pred")
           if any(m in a.models for m in ({"oracle": "M6a", "pred": "M6b"}[k],))}

    rows = []
    for ft in a.feats:
        for seed in a.seeds:
            if ft == "dinov2":
                F = {s: load_npz(a.dinov2, T[s].index.tolist()) for s in T}
            else:
                p = Path(a.feat_dir) / f"p3_{ft}_s{seed}.npz"
                if not p.exists():
                    print(f"[skip] {p} not found (run scripts/extract_p3_features.py on Colab)")
                    continue
                F = {s: load_npz(p, T[s].index.tolist()) for s in T}
            for model in a.models:
                X = F
                if model in ("M6a", "M6b"):
                    I = ING["oracle" if model == "M6a" else "pred"]
                    X = {s: np.hstack([F[s], I[s]]) for s in T}
                head = (DecompHead(lam=a.lam, seed=seed, **HEAD_CFG) if model == "M5"
                        else MLPHead(seed=seed, **HEAD_CFG))
                t0 = time.time()
                head.fit(X["train"], Y["train"], X["val"], Y["val"])
                run_id = f"B_{model}_{ft}-frz_s{seed}"
                res = {"run_id": run_id, "model": model, "feats": ft, "seed": seed, "head": type(head).__name__,
                       "head_cfg": HEAD_CFG | ({"lam": a.lam} if model == "M5" else {}),
                       "in_dim": X["train"].shape[1], "best_epoch": head.best_epoch,
                       "train_sec": round(time.time() - t0, 1)}
                for s in ("val", "test"):
                    p = head.predict(X[s])
                    write_pred(T[s].index, p, out / f"{run_id}_{s}_pred.csv")
                    res[s] = metrics(p, Y[s])
                if model == "M5":                                  # portion vs density split of the error
                    m_hat, d_hat = head.decompose(X["test"])
                    pd.DataFrame({"dish_id": T["test"].index, "mass_pred": m_hat, "mass_true": Y["test"][:, 1],
                                  "pdens_pred": d_hat, "pdens_true": Y["test"][:, 4] / Y["test"][:, 1].clip(min=1),
                                  "protein_pred": m_hat * d_hat, "protein_true": Y["test"][:, 4]}
                                 ).to_csv(out / "P4" / f"{run_id}_decomposition_test.csv", index=False)
                (out / "P4" / f"{run_id}.json").write_text(json.dumps(res, indent=1))
                rows.append({"run_id": run_id, "val_protein_PMAE": res["val"]["protein_PMAE"],
                             "test_protein_PMAE": res["test"]["protein_PMAE"],
                             "test_mass_PMAE": res["test"]["mass_PMAE"], "best_epoch": head.best_epoch,
                             "sec": res["train_sec"]})
                print(f"{run_id:28s} val protein PMAE {rows[-1]['val_protein_PMAE']:5.1f}% | "
                      f"test {rows[-1]['test_protein_PMAE']:5.1f}% | mass {rows[-1]['test_mass_PMAE']:5.1f}% "
                      f"| ep {head.best_epoch:3d} | {res['train_sec']}s", flush=True)
    if rows:
        log = out / "P4" / "heads_log.csv"
        new = pd.DataFrame(rows)
        if log.exists():
            new = pd.concat([pd.read_csv(log), new]).drop_duplicates("run_id", keep="last")
        new.to_csv(log, index=False)


if __name__ == "__main__":
    main()
