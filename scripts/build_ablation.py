"""P4 · final Problem B analysis: model table, ablation matrix (§6.5), champion (§6.3), paired bootstrap
vs M1, conformal intervals (§6.7), M5 error decomposition, and the figures for slides 14-16.

Reads every B_*_{val,test}_pred.csv in the given result folders (P3's and P4's), so it can be rerun at any time.

    python scripts/build_ablation.py --manifest ../P1/n5k/processed/manifest_v1.csv \
        --results ../P3/results/B results/B --latency ../P3/results/B/latency_B.csv --out results/B/P4

Outputs (in --out):
    model_table.csv / .md        one row per config: val & test protein PMAE (mean ± std over seeds), test 95% CI,
                                 Δ vs M1 with paired 95% CI, mass/calorie/fat/carb PMAE, latency
    ablation_protein.md/.csv     §6.5 matrix (val and test), and the same for mass
    champion.json                the chosen model and why; conformal q values; test coverage
    champion_test_intervals.csv  per test dish: prediction, 90% interval (abs and relative), covered?  -> P5
    conformal_subgroups.csv      coverage / PMAE by §8.2 subgroup                                      -> P5
    fig_ablation_matrix.png, fig_model_comparison.png, fig_champion_scatter.png, fig_m5_decomposition.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval import conformal as cf  # noqa: E402
from src.eval.metrics import (NUTR, align, bootstrap_ci, find_runs, load_manifest, load_pred, load_truth,  # noqa: E402
                              metrics, paired_bootstrap)

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

LABELS = {   # config -> (short name, description, row, column) for the ablation matrix
    "B_M0a_mean": ("M0a", "train mean", None, None),
    "B_M0b_dinov2-knn": ("M0b", "kNN retrieval, DINOv2", None, None),
    "B_M1_rgb": ("M1", "RGB ResNet-50 (end-to-end)", "RGB", "none (end-to-end)"),
    "B_M2_rgbd-early": ("M2", "RGB-D early fusion", None, None),
    "B_M3_rgbd-late": ("M3", "RGB-D late fusion", "sensor depth", "none (end-to-end)"),
    "B_M4_pdepth-late": ("M4", "RGB + pseudo-depth", "pseudo-depth", "none (end-to-end)"),
}
FEAT_ROW = {"rgb-frz": "RGB", "pdepth-late-frz": "pseudo-depth", "rgbd-late-frz": "sensor depth", "dinov2-frz": "DINOv2"}
FEAT_NAME = {"rgb-frz": "M1 features", "pdepth-late-frz": "M4 features", "rgbd-late-frz": "M3 features",
             "dinov2-frz": "DINOv2 features"}
MODEL_COL = {"M6n": "none (frozen head)", "M6b": "predicted (P2 A1)", "M6a": "true (oracle)"}
MODEL_DESC = {"M6n": "head only, no ingredients", "M6b": "+ predicted ingredients", "M6a": "+ true ingredients (oracle)",
              "M5": "mass x density head"}
ROWS = ["RGB", "pseudo-depth", "sensor depth", "DINOv2"]
COLS = ["none (end-to-end)", "none (frozen head)", "predicted (P2 A1)", "true (oracle)"]


def describe(config):
    if config in LABELS:
        return LABELS[config]
    _, model, inp = config.split("_", 2)
    return (model, f"{MODEL_DESC.get(model, model)}, {FEAT_NAME.get(inp, inp)}", FEAT_ROW.get(inp),
            MODEL_COL.get(model))


def latency_of(config, lat):
    """CPU ms at batch 1 (P3's table, mean over seeds). Frozen heads cost ~0 on top of their backbone;
    M6b also needs the A1 ingredient classifier (a ResNet-50, ~ same cost as M1)."""
    def p3(tag):
        r = lat[lat.run_id.str.match(rf"^B_{tag}_s\d$")]
        return float(r.cpu_ms_mean.mean()) if len(r) else np.nan
    base = {"B_M1_rgb": "M1_rgb", "B_M2_rgbd-early": "M2_rgbd-early", "B_M3_rgbd-late": "M3_rgbd-late",
            "B_M4_pdepth-late": "M4_pdepth-late"}
    if config in base:
        v = p3(base[config])
        return v + (lat[lat.run_id.str.startswith("Depth")].cpu_ms_mean.mean() if "pdepth" in config else 0)
    if config == "B_M0a_mean":
        return 0.0
    _, model, inp = config.split("_", 2)
    bb = {"rgb-frz": "B_M1_rgb", "rgbd-late-frz": "B_M3_rgbd-late", "pdepth-late-frz": "B_M4_pdepth-late"}.get(inp)
    if bb is None:
        return np.nan                                   # DINOv2 not timed by P3
    v = latency_of(bb, lat)
    if model == "M6b":
        v += p3("M1_rgb")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--latency", default=None)
    ap.add_argument("--out", default="results/B/P4")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.1)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = load_manifest(a.manifest)
    T = {s: load_truth(df, s) for s in ("val", "test")}
    groups = T["test"]["plate_group"].astype(str).to_numpy()
    lat = pd.read_csv(a.latency) if a.latency and Path(a.latency).exists() else pd.DataFrame(columns=["run_id", "cpu_ms_mean"])
    runs = find_runs(*a.results)

    # ---- per-config predictions (list over seeds, aligned to truth order)
    P = {}
    for (cfg, split), g in runs.groupby(["config", "split"]):
        g = g.sort_values("seed")
        P.setdefault(cfg, {})[split] = {int(s): align(load_pred(p), T[split])[0] for s, p in zip(g.seed, g.path)}
    Ytrue = {s: T[s][list(NUTR)].to_numpy(float) for s in T}
    configs = [c for c in P if {"val", "test"} <= set(P[c])]
    ref = "B_M1_rgb"

    rows = []
    for c in configs:
        short, desc, _, _ = describe(c)
        r = {"config": c, "model": short, "description": desc, "seeds": len(P[c]["test"])}
        for s in ("val", "test"):
            ms = [metrics(p, Ytrue[s]) for p in P[c][s].values()]
            for n in NUTR:
                v = [m[f"{n}_PMAE"] for m in ms]
                r[f"{s}_{n}_PMAE"] = float(np.mean(v))
                r[f"{s}_{n}_PMAE_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            r[f"{s}_protein_MAE"] = float(np.mean([m["protein_MAE"] for m in ms]))
            r[f"{s}_protein_R2"] = float(np.mean([m["protein_R2"] for m in ms]))
        preds = list(P[c]["test"].values())
        _, lo, hi = bootstrap_ci(preds, Ytrue["test"], groups, B=a.B)
        r["test_protein_CI_lo"], r["test_protein_CI_hi"] = lo, hi
        if ref in P and c != ref:
            pb = paired_bootstrap(preds, list(P[ref]["test"].values()), Ytrue["test"], groups, B=a.B)
            r.update({"delta_vs_M1": pb["diff"], "delta_lo": pb["lo"], "delta_hi": pb["hi"],
                      "significant_vs_M1": pb["significant"]})
        r["cpu_ms"] = latency_of(c, lat)
        r["oracle"] = short == "M6a"
        rows.append(r)
    tab = pd.DataFrame(rows).sort_values("val_protein_PMAE").reset_index(drop=True)
    tab.to_csv(out / "model_table.csv", index=False)

    def fmt(m, s):
        return f"{m:.1f} ± {s:.1f}" if s else f"{m:.1f}"
    md = ["| Model | Description | Val protein PMAE | Test protein PMAE [95% CI] | Δ vs M1 [paired 95% CI] | Test mass PMAE | CPU ms |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for _, r in tab.iterrows():
        d = "–" if pd.isna(r.get("delta_vs_M1")) else (f"{r.delta_vs_M1:+.1f} [{r.delta_lo:+.1f}, {r.delta_hi:+.1f}]"
                                                         + (" *" if r.significant_vs_M1 else ""))
        md.append(f"| {r.model} | {r.description} | {fmt(r.val_protein_PMAE, r.val_protein_PMAE_std)} | "
                  f"{fmt(r.test_protein_PMAE, r.test_protein_PMAE_std)} [{r.test_protein_CI_lo:.1f}–{r.test_protein_CI_hi:.1f}] | "
                  f"{d} | {r.test_mass_PMAE:.1f} | {'–' if pd.isna(r.cpu_ms) else f'{r.cpu_ms:.0f}'} |")
    md.append("\nSorted by validation protein PMAE. * = paired bootstrap interval (1,000 plate-group resamples) excludes 0. "
              "M6a uses true ingredients at test time (oracle) and is not eligible as champion.")
    (out / "model_table.md").write_text("\n".join(md))

    # ---- ablation matrices
    mats = {}
    for target in ("protein", "mass"):
        for s in ("val", "test"):
            M = pd.DataFrame(np.nan, index=ROWS, columns=COLS)
            for c in configs:
                _, _, row, col = describe(c)
                if row in M.index and col in M.columns:
                    M.loc[row, col] = tab.loc[tab.config == c, f"{s}_{target}_PMAE"].iloc[0]
            M = M.dropna(how="all")
            mats[(target, s)] = M
            M.round(2).to_csv(out / f"ablation_{target}_{s}.csv")
    with open(out / "ablation.md", "w") as f:
        for (target, s), M in mats.items():
            f.write(f"### {target} PMAE (%), {s}, mean of 3 seeds\n\n" + M.round(1).astype(object).where(M.notna(), "–").to_markdown() + "\n\n")

    # ---- champion (§6.3): lowest mean val protein PMAE, oracle excluded; within 1 point -> faster on CPU
    elig = tab[~tab.oracle].sort_values("val_protein_PMAE")
    best = elig.iloc[0]
    close = elig[elig.val_protein_PMAE <= best.val_protein_PMAE + 1.0]
    champ = best
    tie_note = "no other model within 1 point on validation"
    if len(close) > 1:
        timed = close.dropna(subset=["cpu_ms"])
        if len(timed):   # fastest; latencies within 5% count as equal, then the lower validation error wins
            fast = timed[timed.cpu_ms <= timed.cpu_ms.min() * 1.05]
            champ = fast.sort_values("val_protein_PMAE").iloc[0]
        tie_note = ("within 1 point on validation: " + ", ".join(f"{r.model} {r.description} ({r.val_protein_PMAE:.2f}%, "
                    f"{'n/a' if pd.isna(r.cpu_ms) else f'{r.cpu_ms:.0f} ms'})" for _, r in close.iterrows())
                    + " -> fastest timed model (ties within 5% latency -> lower validation error)")

    # ---- conformal on the champion (per seed, then averaged)
    cid = champ.config
    cal_rows, iv_frames = [], []
    for seed in sorted(P[cid]["test"]):
        pv, pt = P[cid]["val"][seed][:, 4], P[cid]["test"][seed][:, 4]
        cal = cf.calibrate(Ytrue["val"][:, 4], pv, a.alpha)
        r = {"seed": seed, **cal}
        for kind in ("abs", "rel"):
            lo, hi = cf.intervals(pt, cal, kind)
            ev = cf.evaluate(Ytrue["test"][:, 4], lo, hi)
            r.update({f"{kind}_{k}": v for k, v in ev.items()})
            if seed == min(P[cid]["test"]):
                iv_frames.append(pd.DataFrame({f"lo_{kind}": lo, f"hi_{kind}": hi,
                                               f"covered_{kind}": (Ytrue["test"][:, 4] >= lo) & (Ytrue["test"][:, 4] <= hi)}))
        cal_rows.append(r)
    calt = pd.DataFrame(cal_rows)
    s0 = min(P[cid]["test"])
    ivs = pd.concat([pd.DataFrame({"dish_id": T["test"].index, "protein_true": Ytrue["test"][:, 4],
                                   "protein_pred": P[cid]["test"][s0][:, 4]})] + iv_frames, axis=1)
    ivs.to_csv(out / "champion_test_intervals.csv", index=False)

    # subgroups (§8.2), seed-0 champion
    t = T["test"]
    q = pd.qcut(t["protein"], 5, labels=[f"Q{i}" for i in range(1, 6)])
    sub = {"protein quintile": q.astype(str), "main protein source": t["main_protein_source"].astype(str),
           "n ingredients": pd.cut(t["n_ingr"], [0, 1, 3, 6, 100], labels=["1", "2-3", "4-6", "7+"]).astype(str),
           "mass tertile": pd.qcut(t["mass"], 3, labels=["light", "medium", "heavy"]).astype(str),
           "depth holes (R7)": t["flag_r7_depth_holes"].map({1: "yes", 0: "no"}).astype(str)}
    srows = []
    e = ivs.protein_pred.to_numpy() - ivs.protein_true.to_numpy()
    for dim, lab in sub.items():
        for g in sorted(lab.unique()):
            m = (lab == g).to_numpy()
            srows.append({"dimension": dim, "group": g, "n": int(m.sum()),
                          "protein_MAE": float(np.abs(e[m]).mean()),
                          "protein_PMAE": float(100 * np.abs(e[m]).mean() / ivs.protein_true[m].mean()),
                          "mean_signed_error": float(e[m].mean()),
                          "coverage_abs": float(ivs.covered_abs[m].mean()), "coverage_rel": float(ivs.covered_rel[m].mean())})
    pd.DataFrame(srows).to_csv(out / "conformal_subgroups.csv", index=False)

    champion = {"config": cid, "model": champ.model, "description": champ.description,
                "rule": "lowest mean validation protein PMAE over seeds; oracle (M6a) excluded; within 1 point -> faster on CPU",
                "tie_break": tie_note,
                "val_protein_PMAE": champ.val_protein_PMAE, "test_protein_PMAE": champ.test_protein_PMAE,
                "test_protein_CI": [champ.test_protein_CI_lo, champ.test_protein_CI_hi],
                "delta_vs_M1": None if pd.isna(champ.get("delta_vs_M1")) else
                [champ.delta_vs_M1, champ.delta_lo, champ.delta_hi, bool(champ.significant_vs_M1)],
                "cpu_ms": None if pd.isna(champ.cpu_ms) else champ.cpu_ms,
                "conformal": {"alpha": a.alpha, "per_seed": calt.to_dict("records"),
                              "q_abs_mean_g": float(calt.q_abs.mean()), "q_rel_mean": float(calt.q_rel.mean()),
                              "test_coverage_abs": float(calt.abs_coverage.mean()),
                              "test_coverage_rel": float(calt.rel_coverage.mean()),
                              "test_mean_width_abs_g": float(calt.abs_mean_width.mean()),
                              "test_mean_width_rel_g": float(calt.rel_mean_width.mean())},
                "for_P5": "champion_test_intervals.csv (seed %d) and conformal_subgroups.csv" % s0}
    (out / "champion.json").write_text(json.dumps(champion, indent=1, default=float))

    figures(tab, mats, P, Ytrue, cid, ivs, out, a.results)
    print((out / "model_table.md").read_text())
    print()
    print((out / "ablation.md").read_text())
    print(f"CHAMPION: {champ.model} - {champ.description} ({cid}) | val {champ.val_protein_PMAE:.2f}% | "
          f"test {champ.test_protein_PMAE:.2f}% [{champ.test_protein_CI_lo:.1f}-{champ.test_protein_CI_hi:.1f}]")
    print(f"  {tie_note}")
    c = champion["conformal"]
    print(f"  90% conformal: abs q = {c['q_abs_mean_g']:.1f} g -> test coverage {100 * c['test_coverage_abs']:.1f}% "
          f"(mean width {c['test_mean_width_abs_g']:.1f} g) | relative q = {c['q_rel_mean']:.2f} -> coverage "
          f"{100 * c['test_coverage_rel']:.1f}% (mean width {c['test_mean_width_rel_g']:.1f} g)")


# ----------------------------------------------------------------------------- figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c8")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2); ax.xaxis.label.set_color(INK2)


def figures(tab, mats, P, Y, cid, ivs, out, result_dirs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 11})
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)

    # 1) ablation matrices (test protein, test mass)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, target in zip(axes, ("protein", "mass")):
        M = mats[(target, "test")]
        V = mats[(target, "val")].reindex(index=M.index, columns=M.columns)
        im = ax.imshow(M.to_numpy(float), cmap=cmap.reversed(), aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iat[i, j]
                if np.isfinite(v):
                    rgba = im.cmap(im.norm(v))
                    dark = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.55
                    ax.text(j, i, f"{v:.1f}%\nval {V.iat[i, j]:.1f}", ha="center", va="center", fontsize=9,
                            color="white" if dark else INK)
                else:
                    ax.text(j, i, "–", ha="center", va="center", color=INK2)
        ax.set_xticks(range(M.shape[1]), [c.replace(" (", "\n(") for c in M.columns], fontsize=8.5)
        ax.set_yticks(range(M.shape[0]), M.index)
        ax.set_title(f"Test {target} PMAE (%) — lower is better")
        ax.set_xlabel("ingredient information →"); ax.set_ylabel("portion (depth) information")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=INK2, length=0)
    fig.text(0.01, 0.01, "Mean of 3 seeds. Column 1 = P3's end-to-end models; other columns = frozen backbone + "
             "new head (P4). Oracle column uses true ingredients at test time.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_ablation_matrix.png", dpi=200); plt.close(fig)

    # 2) model comparison: test protein PMAE with 95% CI, val as hollow marker
    t = tab.sort_values("test_protein_PMAE", ascending=False)
    t = t[t.model != "M0a"]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.2))
    y = np.arange(len(t))
    col = [ORANGE if c == cid else (GRAY if o else BLUE) for c, o in zip(t.config, t.oracle)]
    ax.hlines(y, t.test_protein_CI_lo, t.test_protein_CI_hi, color=col, lw=2)
    ax.scatter(t.test_protein_PMAE, y, color=col, s=40, zorder=3, label="test (95% CI)")
    ax.scatter(t.val_protein_PMAE, y, facecolor="none", edgecolor=INK2, s=36, zorder=3, label="validation")
    ax.set_yticks(y, [f"{m}  {d}" for m, d in zip(t.model, t.description)], fontsize=8.5)
    m1 = tab.loc[tab.config == "B_M1_rgb", "test_protein_PMAE"]
    if len(m1):
        ax.axvline(m1.iloc[0], color=GRAY, lw=1, ls="--"); ax.text(m1.iloc[0], -0.9, " M1 test", color=INK2, fontsize=8)
    ax.set_xlabel("protein PMAE (%), mean of 3 seeds")
    ax.set_title("Protein error by model (orange = champion, gray = oracle)", loc="left")
    ax.set_ylim(-1.2, len(t) - 0.5)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax); fig.tight_layout(); fig.savefig(out / "fig_model_comparison.png", dpi=200); plt.close(fig)

    # 3) champion scatter with conformal intervals
    fig, ax = plt.subplots(figsize=(5.2, 5))
    yt, yp = ivs.protein_true.to_numpy(), ivs.protein_pred.to_numpy()
    lim = max(yt.max(), yp.max()) * 1.05
    ax.vlines(yt, ivs.lo_abs, ivs.hi_abs, color=SEQ[1], lw=1, zorder=1, label="90% conformal interval")
    cov = ivs.covered_abs.to_numpy()
    ax.scatter(yt[cov], yp[cov], s=12, color=BLUE, zorder=2, label="inside interval")
    ax.scatter(yt[~cov], yp[~cov], s=14, color=ORANGE, zorder=3, label="outside interval")
    ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls="--")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("true protein (g)"); ax.set_ylabel("predicted protein (g)")
    ax.set_title(f"Champion on test (seed 0): coverage {100 * cov.mean():.0f}%")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax); fig.tight_layout(); fig.savefig(out / "fig_champion_scatter.png", dpi=200); plt.close(fig)

    # 4) M5 portion vs density error (best M5 config by validation)
    m5 = tab[tab.model == "M5"].sort_values("val_protein_PMAE")
    if len(m5):
        cfg = m5.iloc[0].config
        f = None
        for d in result_dirs:
            cand = Path(d) / "P4" / f"{cfg}_s0_decomposition_test.csv"
            if cand.exists():
                f = cand
        if f is not None:
            d = pd.read_csv(f)
            ok = (d.protein_true > 1) & (d.mass_true > 1)
            em = np.log(d.mass_pred[ok] / d.mass_true[ok])
            ed = np.log(d.pdens_pred[ok] / d.pdens_true[ok].clip(lower=1e-4))
            share_m = float(np.mean(np.abs(em) > np.abs(ed)))
            fig, ax = plt.subplots(figsize=(5.2, 5))
            ax.scatter(em, ed, s=10, color=BLUE, alpha=0.7)
            r = np.nanpercentile(np.abs(np.r_[em, ed]), 99)
            ax.axhline(0, color=GRAY, lw=1); ax.axvline(0, color=GRAY, lw=1)
            ax.plot([-r, r], [r, -r], color=INK2, lw=1, ls=":")
            ax.set_xlim(-r, r); ax.set_ylim(-r, r)
            ax.set_xlabel("log(predicted / true mass)   ← portion error →")
            ax.set_ylabel("log(predicted / true protein density)")
            ax.set_title(f"M5: density error dominates in {100 * (1 - share_m):.0f}% of test dishes")
            ax.text(0.02, 0.02, "dotted line: errors cancel (protein exact)", transform=ax.transAxes, fontsize=8, color=INK2)
            _style(ax); fig.tight_layout(); fig.savefig(out / "fig_m5_decomposition.png", dpi=200); plt.close(fig)
            (out / "m5_decomposition.json").write_text(json.dumps(
                {"config": cfg, "seed": 0, "n": int(ok.sum()), "share_portion_error_larger": share_m,
                 "median_abs_log_mass_error": float(np.median(np.abs(em))),
                 "median_abs_log_density_error": float(np.median(np.abs(ed)))}, indent=1))

    # 5) residuals (§6.4): signed error vs truth and Bland-Altman, M1 vs champion (seed 0)
    pair = [c for c in ("B_M1_rgb", cid) if c in P]
    pair = list(dict.fromkeys(pair))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    yt = Y["test"][:, 4]
    for c, color in zip(pair, (GRAY, ORANGE) if len(pair) == 2 else (ORANGE,)):
        yp = P[c]["test"][min(P[c]["test"])][:, 4]
        name = describe(c)[0]
        e = yp - yt
        axes[0].scatter(yt, e, s=10, color=color, alpha=0.6, label=name)
        # binned mean signed error, so the trend is readable
        bins = np.quantile(yt, np.linspace(0, 1, 9))
        mid, mean = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (yt >= lo) & (yt <= hi)
            mid.append(yt[m].mean()); mean.append(e[m].mean())
        axes[0].plot(mid, mean, color=color, lw=2)
        avg, d = (yp + yt) / 2, yp - yt
        md_, sd = d.mean(), d.std(ddof=1)
        axes[1].scatter(avg, d, s=10, color=color, alpha=0.6, label=f"{name}: bias {md_:+.1f} g, LoA ±{1.96 * sd:.1f} g")
        for v in (md_, md_ - 1.96 * sd, md_ + 1.96 * sd):
            axes[1].axhline(v, color=color, lw=1, ls="--" if v != md_ else "-")
    axes[0].axhline(0, color=INK2, lw=1)
    axes[0].set_xlabel("true protein (g)"); axes[0].set_ylabel("predicted − true (g)")
    axes[0].set_title("Residual vs truth (line = binned mean)", loc="left", fontsize=10)
    axes[1].set_xlabel("mean of predicted and true protein (g)"); axes[1].set_ylabel("predicted − true (g)")
    axes[1].set_title("Bland–Altman (dashed = 95% limits of agreement)", loc="left", fontsize=10)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, loc="lower left"); _style(ax)
    fig.tight_layout(); fig.savefig(out / "fig_residuals_bland_altman.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
