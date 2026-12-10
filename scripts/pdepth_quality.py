"""P3 · Pseudo-depth quality report (proposal §6.2): how well Depth Anything V2 matches the sensor.

For every dish of the chosen split (default: test, keep == 1) it compares the pseudo-depth map with
P1's sensor height map (height224/, 0-15 cm above the table, holes filled by nearest neighbour):

  * Pearson r between pseudo-depth and sensor height. r does not change under a scale + shift, so
    it equals r after the per-image least-squares alignment the proposal asks for.
  * height RMSE (mm) after a least-squares scale + shift fit of pseudo-depth to height.
  * AbsRel in metric depth, the usual monocular-depth metric: sensor depth = table_depth_m - height;
    the pseudo map (relative inverse depth) is aligned by least squares to 1 / sensor depth, inverted,
    and AbsRel = mean(|pred - gt| / gt). The camera is ~36 cm above an almost flat scene, so AbsRel is
    small by construction; Pearson r is the more telling number.

Each metric is computed on two regions: "all" pixels, and "plate_food" (> 15 mm above the table,
i.e. scale + plate + food). With --raw_mask (needs imagery/.../depth_raw.png) pixels that are holes in
the raw sensor depth are excluded; without it the hole-filled height map is used everywhere.
Results are also split by P1's flag_r7_depth_holes (> 30% missing depth).

    python scripts/pdepth_quality.py --data_root /content/n5k --out results/B
Outputs: pdepth_quality_{split}.csv (per dish), pdepth_quality_{split}.json (summary),
         pdepth_examples_{split}.png (6 examples, if matplotlib is installed)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HEIGHT_CLIP_M = 0.15
SUPPORT_M = 0.015


def lstsq_fit(x, y):
    A = np.c_[x, np.ones_like(x)]
    (s, t), *_ = np.linalg.lstsq(A, y, rcond=None)
    return s, t


def dish_metrics(p, h_m, table_m, mask):
    out = {}
    regions = {"all": mask, "plate_food": mask & (h_m > SUPPORT_M)}
    for name, m in regions.items():
        if m.sum() < 100 or np.std(p[m]) < 1e-6 or np.std(h_m[m]) < 1e-6:
            out.update({f"{name}_r": np.nan, f"{name}_rmse_mm": np.nan, f"{name}_absrel": np.nan, f"{name}_px": int(m.sum())})
            continue
        x, y = p[m].astype(np.float64), h_m[m].astype(np.float64)
        r = float(np.corrcoef(x, y)[0, 1])
        s, t = lstsq_fit(x, y)
        rmse = float(np.sqrt(np.mean((s * x + t - y) ** 2)) * 1000)
        absrel = np.nan
        if np.isfinite(table_m):
            d_gt = table_m - y                                      # metres from the camera
            ok = d_gt > 0.05
            s2, t2 = lstsq_fit(x[ok], 1.0 / d_gt[ok])             # align in inverse-depth space
            d_pred = 1.0 / np.clip(s2 * x[ok] + t2, 1e-3, None)
            absrel = float(np.mean(np.abs(d_pred - d_gt[ok]) / d_gt[ok]))
        out.update({f"{name}_r": r, f"{name}_rmse_mm": rmse, f"{name}_absrel": absrel, f"{name}_px": int(m.sum())})
    return out


def raw_valid_mask(path, size=224):
    with Image.open(path) as im:
        raw = np.asarray(im)
    if raw.ndim == 3:
        raw = raw[..., 0]
    m = Image.fromarray((raw > 0).astype(np.uint8) * 255).resize((size, size), Image.NEAREST)
    return np.asarray(m) > 0


def summarise(df, cols):
    return {c: {"mean": float(df[c].mean()), "median": float(df[c].median()), "n": int(df[c].notna().sum())} for c in cols}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--pseudo_depth_dir", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--raw_mask", action="store_true", help="exclude raw-sensor holes (needs depth_raw.png)")
    ap.add_argument("--out", default="results/B")
    ap.add_argument("--fig_dir", default=None, help="default: same as --out")
    a = ap.parse_args(argv)

    root = Path(a.data_root)
    pdir = Path(a.pseudo_depth_dir) if a.pseudo_depth_dir else root / "pseudo_depth"
    man = pd.read_csv(a.manifest or root / "processed" / "manifest_v1.csv", dtype={"dish_id": str})
    man = man[(man["split"] == a.split) & (man["keep"] == 1)]
    rows, missing = [], 0
    for r in man.itertuples():
        pf = pdir / f"{r.dish_id}.npy"
        if not pf.exists():
            missing += 1
            continue
        p = np.load(pf).astype(np.float32).squeeze()
        h = np.load(root / r.height_path).astype(np.float32).squeeze()
        mask = np.ones_like(h, bool)
        if a.raw_mask:
            mask = raw_valid_mask(root / r.depth_path, h.shape[0])
        rec = {"dish_id": r.dish_id, "flag_r7_depth_holes": int(r.flag_r7_depth_holes),
               "depth_hole_ratio": float(r.depth_hole_ratio)}
        rec.update(dish_metrics(p, h * HEIGHT_CLIP_M, float(r.table_depth_m), mask))
        rows.append(rec)
    if missing:
        print(f"warning: {missing} dishes have no pseudo-depth file in {pdir}")
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"pdepth_quality_{a.split}.csv", index=False)
    cols = [c for c in df.columns if c.endswith(("_r", "_rmse_mm", "_absrel"))]
    summary = {"split": a.split, "n_dishes": len(df), "missing_pseudo_depth": missing,
               "mask": "raw sensor holes excluded" if a.raw_mask else "hole-filled height map (holes not excluded)",
               "overall": summarise(df, cols),
               "r7_depth_holes": summarise(df[df.flag_r7_depth_holes == 1], cols),
               "no_r7": summarise(df[df.flag_r7_depth_holes == 0], cols)}
    (out / f"pdepth_quality_{a.split}.json").write_text(json.dumps(summary, indent=1))
    o = summary["overall"]
    print(f"{len(df)} {a.split} dishes | Pearson r: all {o['all_r']['mean']:.3f} (median {o['all_r']['median']:.3f}), "
          f"plate+food {o['plate_food_r']['mean']:.3f} | AbsRel all {o['all_absrel']['mean']:.4f}, "
          f"plate+food {o['plate_food_absrel']['mean']:.4f} | height RMSE plate+food {o['plate_food_rmse_mm']['mean']:.1f} mm")
    for k in ("r7_depth_holes", "no_r7"):
        s = summary[k]
        print(f"  {k:15s} n={s['all_r']['n']:3d}  r(all) {s['all_r']['mean']:.3f}  r(plate+food) {s['plate_food_r']['mean']:.3f}")

    try:                                   # example figure for the slides (§12 page 13)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        q = df.dropna(subset=["all_r"]).sort_values("all_r")
        pick = q.iloc[np.linspace(0, len(q) - 1, 6).astype(int)] if len(q) >= 6 else q
        fig, ax = plt.subplots(len(pick), 3, figsize=(7.5, 2.5 * len(pick)))
        ax = np.atleast_2d(ax)
        for i, rec in enumerate(pick.itertuples()):
            row = man.set_index("dish_id").loc[rec.dish_id]
            with Image.open(root / row.rgb_path) as im:
                rgb = np.asarray(im.convert("RGB").resize((224, 224)))
            ax[i, 0].imshow(rgb)
            ax[i, 1].imshow(np.load(root / row.height_path).astype(np.float32), cmap="magma")
            ax[i, 2].imshow(np.load(pdir / f"{rec.dish_id}.npy").astype(np.float32), cmap="magma")
            ax[i, 0].set_ylabel(f"r = {rec.all_r:.2f}", fontsize=9)
            for j in range(3):
                ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        for j, t in enumerate(["RGB", "sensor height", "Depth Anything V2-S"]):
            ax[0, j].set_title(t, fontsize=10)
        fig.tight_layout()
        fd = Path(a.fig_dir) if a.fig_dir else out
        fd.mkdir(parents=True, exist_ok=True)
        fig.savefig(fd / f"pdepth_examples_{a.split}.png", dpi=150)
        print(f"saved {fd / f'pdepth_examples_{a.split}.png'} (rows sorted from worst to best r)")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
