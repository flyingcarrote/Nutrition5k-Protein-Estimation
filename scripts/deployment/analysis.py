#!/usr/bin/env python3
"""P5: final P4-selected M3 champion versus M1 subgroup/error analysis (no retraining).

Run ``python analysis.py`` after the merged runtime has been prepared. Quantile
boundaries are fitted on retained test rows for retrospective description and reused for both evaluation
splits, all models and seeds. Family statistics average seed-level METRICS, never
predictions. Cluster bootstrap intervals condition on these three fitted seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from inference import DEFAULT_ROOT

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runtime/matplotlib"))
SEEDS = (0, 1, 2)
MODELS = {"M1": "B_M1_rgb", "M3": "B_M3_rgbd-late"}
LABELS = {"M1": "M1 · RGB", "M3": "M3 · final champion (RGB + sensor depth)"}
TARGETS = ("calories", "mass", "fat", "carb", "protein")
METRICS = ("mae", "pmae_pct", "signed_error", "rmse")
DIMENSIONS = {
    "protein_quintile": "Protein quintile (test boundaries)",
    "protein_source": "Main protein source",
    "complexity": "Ingredient count",
    "mass_tertile": "Mass tertile (test boundaries)",
    "brightness_tertile": "Brightness tertile (test boundaries)",
    "depth_holes": "Raw depth missing pixels",
}


def unique_ids(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if "dish_id" not in frame:
        raise ValueError(f"{name}: missing dish_id column")
    if frame.dish_id.isna().any() or frame.dish_id.astype(str).str.strip().eq("").any():
        raise ValueError(f"{name}: null/empty dish IDs")
    if frame.dish_id.duplicated().any():
        examples = frame.loc[frame.dish_id.duplicated(), "dish_id"].head(3).tolist()
        raise ValueError(f"{name}: duplicate dish IDs: {examples}")
    return frame.set_index("dish_id")


def align_predictions(frame: pd.DataFrame, expected_ids, name="predictions") -> pd.DataFrame:
    """Reject missing/extra/duplicate IDs; align only after exact-set validation."""
    out = unique_ids(frame, name)
    expected = pd.Index(expected_ids, name="dish_id")
    if expected.has_duplicates:
        raise ValueError("expected IDs contain duplicates")
    missing, extra = expected.difference(out.index), out.index.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(f"{name}: ID mismatch: {len(missing)} missing, {len(extra)} extra; "
                         f"examples missing={list(missing[:3])}, extra={list(extra[:3])}")
    if not set(TARGETS) <= set(out.columns):
        raise ValueError(f"{name}: missing target columns {set(TARGETS) - set(out.columns)}")
    out = out.loc[expected, list(TARGETS)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError(f"{name}: non-finite prediction")
    return out


def metrics(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if actual.ndim != 1 or predicted.shape != actual.shape:
        raise ValueError("metrics requires matching one-dimensional arrays")
    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError("metrics requires finite inputs")
    if not len(actual):
        return dict(n=0, target_mean=np.nan, mae=np.nan, pmae_pct=np.nan,
                    signed_error=np.nan, rmse=np.nan, pmae_unstable=True)
    error = predicted - actual
    mae, mean = float(np.abs(error).mean()), float(actual.mean())
    return dict(n=len(actual), target_mean=mean, mae=mae,
                pmae_pct=100 * mae / mean if mean > 0 else np.nan,
                signed_error=float(error.mean()), rmse=float(np.sqrt((error ** 2).mean())),
                pmae_unstable=bool(mean < 5.0))


def quantile_labels(values, cuts, prefix):
    """Right-closed bins: values at a boundary belong to the lower bin."""
    idx = np.searchsorted(np.asarray(cuts), np.asarray(values, float), side="left")
    return np.array([f"{prefix}{i + 1}" for i in idx])


def subgroup_masks(frame, cuts, ingredient_columns):
    masks = [("overall", "all", np.ones(len(frame), dtype=bool))]
    settings = [("protein_quintile", "protein", "Q", 5),
                ("mass_tertile", "mass", "T", 3),
                ("brightness_tertile", "brightness", "T", 3)]
    for dimension, field, prefix, count in settings:
        labels = quantile_labels(frame[field], cuts[field], prefix)
        masks.extend((dimension, f"{prefix}{i}", labels == f"{prefix}{i}") for i in range(1, count + 1))
    for source in ("animal", "plant", "other", "low"):
        masks.append(("protein_source", source, frame.main_protein_source.eq(source).to_numpy()))
    count = frame.n_ingr.to_numpy()
    for label, mask in [("1", count == 1), ("2–3", (count >= 2) & (count <= 3)),
                        ("4–6", (count >= 4) & (count <= 6)), ("7+", count >= 7)]:
        masks.append(("complexity", label, mask))
    holes = frame.flag_r7_depth_holes.to_numpy().astype(bool)
    masks.extend([("depth_holes", "≤30% holes", ~holes), ("depth_holes", ">30% holes", holes)])
    for column in ingredient_columns:
        present = frame[column].to_numpy().astype(bool)
        masks.extend([(column, "absent", ~present), (column, "present", present)])
    return masks


def paired_cluster_bootstrap(actual, predictions_m1, predictions_m3, groups,
                             n_boot=1000, seed=20261207):
    """M3−M1 MAE, paired by dish and seed, resampling complete plate clusters.

    Input prediction shape is (seeds, dishes). A bootstrap draw samples G plate
    groups with replacement and includes all dishes in each sampled group.
    The SAME draw is used for both models and all seeds. Family draws average
    seed MAE differences, not predictions; they do not estimate unseen-seed
    training variability. Group selection is uniform; metrics are dish-weighted.
    """
    y = np.asarray(actual, float)
    p1, p3 = np.asarray(predictions_m1, float), np.asarray(predictions_m3, float)
    groups = np.asarray(groups)
    if p1.ndim != 2 or p1.shape != p3.shape or p1.shape[1] != len(y) or len(groups) != len(y):
        raise ValueError("bootstrap requires matching (seeds, dishes) predictions and groups")
    if n_boot < 2 or not len(y):
        raise ValueError("bootstrap requires >=2 draws and a nonempty subgroup")
    if not np.isfinite(y).all() or not np.isfinite(p1).all() or not np.isfinite(p3).all():
        raise ValueError("bootstrap requires finite inputs")
    _, inverse = np.unique(groups, return_inverse=True)
    g = int(inverse.max()) + 1
    delta = np.abs(p3 - y) - np.abs(p1 - y)
    group_n = np.bincount(inverse, minlength=g)
    group_sums = np.array([np.bincount(inverse, weights=row, minlength=g) for row in delta])
    counts = np.random.default_rng(seed).multinomial(g, np.full(g, 1 / g), size=n_boot)
    draws = (counts @ group_sums.T) / (counts @ group_n)[:, None]
    intervals = np.quantile(draws, [.025, .975], axis=0)
    family_draws = draws.mean(axis=1)
    return {
        "n": len(y), "n_plates": g, "n_boot": n_boot,
        "seed_differences": delta.mean(axis=1).tolist(),
        "seed_ci_low": intervals[0].tolist(), "seed_ci_high": intervals[1].tolist(),
        "family_difference": float(delta.mean(axis=1).mean()),
        "family_ci_low": float(np.quantile(family_draws, .025)),
        "family_ci_high": float(np.quantile(family_draws, .975)),
        "ci_degenerate_single_plate": bool(g == 1),
    }


def family_summary(seed_rows):
    keys = ["split", "model", "dimension", "subgroup", "target"]
    rows = []
    for key, group in seed_rows.groupby(keys, sort=False, dropna=False):
        if set(group.seed) != set(SEEDS) or len(group) != len(SEEDS):
            raise ValueError(f"Incomplete seed family: {key}")
        record = dict(zip(keys, key))
        record.update(n=int(group.n.iloc[0]), n_plates=int(group.n_plates.iloc[0]),
                      n_seeds=len(group), target_mean=float(group.target_mean.iloc[0]),
                      pmae_unstable=bool(group.pmae_unstable.iloc[0]))
        for metric in METRICS:
            record[metric + "_mean"] = float(group[metric].mean())
            record[metric + "_sd"] = float(group[metric].std(ddof=1))
        rows.append(record)
    return pd.DataFrame(rows)


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def save_json(path, value):
    path.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def validate_manifest(path):
    raw = pd.read_csv(path, dtype={"dish_id": str})
    manifest = unique_ids(raw, "manifest")
    required = set(TARGETS) | {"split", "keep", "plate_group", "n_ingr", "brightness",
                               "main_protein_source", "flag_r7_depth_holes", "depth_hole_ratio"}
    if not required <= set(manifest.columns):
        raise ValueError(f"manifest missing columns: {required - set(manifest.columns)}")
    if not manifest.keep.isin([0, 1]).all():
        raise ValueError("manifest keep must be binary")
    kept = manifest.loc[manifest.keep == 1].copy()
    if not set(kept.split) <= {"train", "val", "test"}:
        raise ValueError("unexpected kept split")
    numeric = list(TARGETS) + ["n_ingr", "brightness", "depth_hole_ratio"]
    if not np.isfinite(kept[numeric].to_numpy(dtype=float)).all():
        raise ValueError("non-finite targets/subgroup covariates in retained manifest")
    if (kept[list(TARGETS)] < 0).any().any():
        raise ValueError("negative nutrition ground truth")
    if kept.plate_group.isna().any():
        raise ValueError("missing plate_group")
    if not kept.main_protein_source.isin(["animal", "plant", "other", "low"]).all():
        raise ValueError("unknown protein source")
    if (kept.n_ingr < 1).any() or (kept.n_ingr % 1 != 0).any():
        raise ValueError("ingredient count must be a positive integer")
    if not kept.flag_r7_depth_holes.isin([0, 1]).all():
        raise ValueError("depth-hole flag must be binary")
    if not (kept.flag_r7_depth_holes.astype(bool) == (kept.depth_hole_ratio > .3)).all():
        raise ValueError("depth-hole flags disagree with >30% threshold")
    for split in ("train", "val", "test"):
        if not (kept.split == split).any():
            raise ValueError(f"empty split: {split}")
    if kept.groupby("plate_group").split.nunique().max() > 1:
        raise ValueError("plate groups overlap retained splits")
    ingredients = [c for c in kept if c.startswith("ingr_top30_")]
    if len(ingredients) != 30 or not kept[ingredients].isin([0, 1]).all().all():
        raise ValueError("expected 30 binary ingredient labels")
    return kept, ingredients


def make_figures(output, family, bootstrap, frames, predictions, ingredient_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#f8fafc", "axes.facecolor": "#f8fafc",
                         "axes.titleweight": "bold", "savefig.facecolor": "#f8fafc"})
    colors = {"M1": "#2563eb", "M3": "#d97706"}
    test = family[(family.split == "test") & (family.target == "protein")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, (dimension, title) in zip(axes.flat, DIMENSIONS.items()):
        view = test[test.dimension == dimension]
        labels = list(view.subgroup.drop_duplicates())
        x = np.arange(len(labels))
        for j, model in enumerate(MODELS):
            model_view = view[view.model == model].set_index("subgroup").reindex(labels)
            ax.bar(x + (j - .5) * .36, model_view.mae_mean, width=.36,
                   yerr=model_view.mae_sd, capsize=3, color=colors[model], label=LABELS[model])
        n = view[view.model == "M1"].set_index("subgroup").reindex(labels).n
        ax.set_xticks(x, [f"{label}\nn={count}" for label, count in zip(labels, n)], fontsize=9)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("Protein MAE (g)")
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.98, .97), frameon=False)
    fig.suptitle("Where protein errors concentrate", x=.055, y=.98, ha="left", fontsize=19)
    fig.text(.055, .025, "499 held-out dishes · bars = mean of 3 seed MAEs · error bars = sample SD across seeds\n"
             "All bin boundaries come from held-out test outcomes/covariates for retrospective description. Subgroups are observational, not causal.", color="#475569")
    fig.tight_layout(rect=(.025, .075, .99, .925))
    fig.savefig(output / "subgroup_protein_mae.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    truth = frames["test"].protein.to_numpy()
    upper = float(max(truth.max(), *(predictions[("test", m, 0)].protein.max() for m in MODELS))) * 1.04
    for ax, model in zip(axes[:2], MODELS):
        pred = predictions[("test", model, 0)].protein.to_numpy()
        ax.scatter(truth, pred, s=16, alpha=.45, color=colors[model], edgecolors="none")
        ax.plot([0, upper], [0, upper], color="#64748b", linestyle="--", linewidth=1)
        ax.set(xlim=(0, upper), ylim=(0, upper), xlabel="True protein (g)", ylabel="Predicted protein (g)")
        ax.set_title(f"{LABELS[model]} · fixed seed 0", loc="left", fontsize=11)
    ax = axes[2]
    view = test[test.dimension == "protein_quintile"]
    labels = list(view.subgroup.drop_duplicates())
    for j, model in enumerate(MODELS):
        m = view[view.model == model].set_index("subgroup").reindex(labels)
        ax.errorbar(np.arange(len(labels)) + (j - .5) * .12, m.signed_error_mean,
                    yerr=m.signed_error_sd, capsize=4, marker="o", color=colors[model], label=model)
    ax.axhline(0, color="#64748b", linewidth=1)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_xlabel("Protein quintile (test boundaries)")
    ax.set_ylabel("Mean predicted − true protein (g)")
    ax.set_title("Bias across all 3 seeds", loc="left", fontsize=11)
    ax.legend(frameon=False)
    fig.suptitle("Systematic over- and underestimation", x=.055, y=.99, ha="left", fontsize=18)
    fig.text(.055, .025, "Scatter plots use pre-specified seed 0 for illustration. Bias curves average seed metrics; bars are seed SD.", color="#475569")
    fig.tight_layout(rect=(.025, .07, .99, .91))
    fig.savefig(output / "protein_residual_patterns.png", dpi=180)
    plt.close(fig)

    cols = list(ingredient_names)
    fig, axes = plt.subplots(1, 2, figsize=(14, 14), sharey=True)
    y = np.arange(len(cols))
    for ax, model in zip(axes, MODELS):
        for shift, presence, color, marker in [(-.13, "absent", "#94a3b8", "o"),
                                                (.13, "present", colors[model], "D")]:
            rows = test[(test.model == model) & (test.subgroup == presence)].set_index("dimension").reindex(cols)
            ax.errorbar(rows.mae_mean, y + shift, xerr=rows.mae_sd, fmt=marker, markersize=4,
                        color=color, capsize=2, linestyle="none", label=presence.title())
        ax.set_title(LABELS[model], loc="left")
        ax.set_xlabel("Protein MAE (g), mean ± seed SD")
        ax.grid(axis="x", alpha=.2)
        ax.legend(frameon=False, loc="lower right")
    counts = test[(test.model == "M1") & (test.subgroup == "present")].set_index("dimension").reindex(cols).n
    axes[0].set_yticks(y, [f"{ingredient_names[c]} (n={int(n)})" for c, n in zip(cols, counts)])
    axes[0].invert_yaxis()
    fig.suptitle("Ingredient-associated errors", x=.035, y=.985, ha="left", fontsize=18)
    fig.text(.035, .015, "Presence comes from ground-truth ≥5 g labels. Ingredients co-occur; portion size and other foods confound comparisons.\n"
             "Shown for all Top-30 labels in training-vocabulary order; n counts test dishes with the ingredient present.", color="#475569")
    fig.tight_layout(rect=(.015, .055, .99, .95))
    fig.savefig(output / "ingredient_presence_errors.png", dpi=180)
    plt.close(fig)

    boot = bootstrap[(bootstrap.split == "test") & (bootstrap.seed == "family") &
                     (bootstrap.dimension.isin(["overall", *DIMENSIONS]))].copy()
    labels = ["Overall" if r.dimension == "overall" else f"{r.dimension.replace('_', ' ')} · {r.subgroup}"
              for r in boot.itertuples()]
    fig, ax = plt.subplots(figsize=(12, 9))
    for i, r in enumerate(boot.itertuples()):
        color = "#0f766e" if r.difference < 0 else "#b45309"
        ax.plot([r.ci_low, r.ci_high], [i, i], color=color, linewidth=2)
        ax.plot(r.difference, i, "o", color=color, markersize=5)
    ax.axvline(0, color="#64748b", linestyle="--", linewidth=1)
    ax.set_yticks(np.arange(len(boot)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("M3 − M1 protein MAE (g) · negative favors M3")
    ax.set_title("Paired comparison preserving plate dependence", loc="left", fontsize=17, pad=18)
    fig.text(.035, .018, "95% percentile intervals from 1,000 paired plate-group bootstrap draws; conditional on these 3 seeds.\n"
             "Each draw includes all subgroup dishes on sampled plates. Intervals are exploratory and unadjusted for multiple comparisons.", color="#475569")
    fig.tight_layout(rect=(.015, .075, .99, .99))
    fig.savefig(output / "paired_plate_bootstrap.png", dpi=180)
    plt.close(fig)


def write_findings(output, family, bootstrap, cuts, provenance):
    p = family[(family.target == "protein") & (family.dimension == "overall")]
    lines = ["# P5: subgroup and systematic-error analysis", "",
             "M3 (RGB + sensor depth) is the final champion selected by P4 on validation; M1 (RGB) is the reference. All results below use existing held-out predictions; P5 performs no test-based model promotion or refitting.", "",
             "## Overall results", "",
             "Values are **mean ± sample SD of the three seed metrics**, not metrics of averaged predictions.", "",
             "| Split | Model | Dishes | Protein MAE (g) | PMAE (%) | Signed error (g) |",
             "|---|---|---:|---:|---:|---:|"]
    for r in p.itertuples():
        lines.append(f"| {r.split} | {LABELS[r.model]} | {r.n} | {r.mae_mean:.3f} ± {r.mae_sd:.3f} | "
                     f"{r.pmae_pct_mean:.2f} ± {r.pmae_pct_sd:.2f} | {r.signed_error_mean:.3f} ± {r.signed_error_sd:.3f} |")
    lines.extend(["", "PMAE = 100 × MAE / mean true protein **within the subgroup**. This is a ratio of means, not mean per-dish percentage error. It can be unstable or exceed 100% for low-protein groups; zero-denominator values are undefined. The CSV flags subgroup mean protein below 5 g as a caution, not as an exclusion.", "",
                  "## Paired uncertainty", ""])
    for split in ("val", "test"):
        b = bootstrap[(bootstrap.split == split) & (bootstrap.dimension == "overall") & (bootstrap.seed == "family")].iloc[0]
        lines.append(f"- {split.title()}: M3 − M1 MAE = **{b.difference:+.3f} g**, 95% paired plate-bootstrap interval **[{b.ci_low:+.3f}, {b.ci_high:+.3f}] g** ({int(b.n_plates)} plate groups; {int(b.n)} dishes).")
    lines.extend(["", "The 1,000 bootstrap draws resample plate groups with replacement, retaining all subgroup dishes per selected group. Each draw is paired across models and all three matched seeds. Family draws average the three seed MAE differences; they do not form an ensemble. Protein, mass, and brightness cut points use held-out test data for retrospective stratification as specified in the proposal; they are reused across models/seeds and for the supplementary validation tables. They never select or tune a model. These intervals reflect evaluation-sample variation conditional on the three trained seeds, not uncertainty over future training seeds. The separate sample SD summarizes observed seed variation. Subgroup intervals are exploratory and not multiplicity-adjusted.", "",
                  "## Test error patterns", ""])
    test = family[(family.split == "test") & (family.target == "protein")]
    for model in MODELS:
        q = test[(test.model == model) & (test.dimension == "protein_quintile")].set_index("subgroup")
        low, high = q.loc["Q1"], q.loc["Q5"]
        lines.append(f"- {model}: lowest protein bin has MAE {low.mae_mean:.2f} g and signed error {low.signed_error_mean:+.2f} g (n={int(low.n)}); highest bin has MAE {high.mae_mean:.2f} g and signed error {high.signed_error_mean:+.2f} g (n={int(high.n)}). Positive signed error means overestimation.")
        h = test[(test.model == model) & (test.dimension == "depth_holes")].set_index("subgroup")
        lines.append(f"- {model}: >30% depth-hole dishes have MAE {h.loc['>30% holes', 'mae_mean']:.2f} g (n={int(h.loc['>30% holes', 'n'])}), versus {h.loc['≤30% holes', 'mae_mean']:.2f} g on the remaining dishes. This is an association, not a controlled depth-quality effect.")
    lines.extend(["", "The figures and full CSVs also show protein-source, ingredient-count complexity (1, 2–3, 4–6, 7+), mass, brightness, and all 30 ingredient present/absent comparisons. Ingredient associations are confounded by co-occurrence, portion size, and protein level. Small subgroups and plates warrant caution; no subgroup was excluded for poor performance.", "",
                  "## Shared descriptive bins and validation", ""])
    for field, cut in cuts.items():
        lines.append(f"- {field}: test-defined descriptive internal cut points = {', '.join(f'{x:.6g}' for x in cut)}. Boundaries are right-closed and extend to ±infinity. Ties remain together, so group sizes need not be equal.")
    lines.extend(["- All 12 input CSVs must have unique IDs, finite predictions for all five nutrition targets, and exactly the retained manifest IDs for their split; inputs are reindexed by dish_id after validation.",
                  "- Manifest checks require finite subgroup covariates, 30 binary ingredient labels, nonempty splits, and no retained plate-group overlap between splits.",
                  "- Input hashes and counts are in provenance.json. No input prediction is clipped, recalibrated, or changed.", "",
                  "## Calibrated intervals and separate perturbation results", "",
                  "Run interval_analysis.py for independently verified P4 per-seed calibration, overall/subgroup coverage and widths, and newly calibrated M1 reference intervals. Those results use saved P3 predictions; outputs/deployment separately validates and calibrates the exact CPU ONNX M3 seed-0 runtime. Bootstrap intervals for a mean error difference are not per-dish prediction intervals. Background perturbation is reported separately in outputs/background.", "",
                  "## Outputs", "",
                  "- overall_metrics_by_seed.csv / overall_metrics_summary.csv: all five nutrition targets, both splits.",
                  "- subgroup_metrics_by_seed.csv / subgroup_metrics_summary.csv: protein metrics for every specified subgroup and ingredient presence state.",
                  "- paired_plate_bootstrap.csv: seed-specific and family M3−M1 comparisons with cluster intervals.",
                  "- residuals_by_seed.csv: dish-aligned per-seed protein truths, predictions, residuals, and plate IDs.",
                  "- subgroup_protein_mae.png, protein_residual_patterns.png, ingredient_presence_errors.png, paired_plate_bootstrap.png.",
                  "- summary.json, bin_definitions.json, provenance.json, findings.md.", ""])
    (output / "findings.md").write_text("\n".join(lines))


def run(runtime, output):
    champion_path = runtime / "P4/results/B/P4/champion.json"
    champion = json.loads(champion_path.read_text())
    if champion.get("config") != MODELS["M3"]:
        raise ValueError("P4 champion changed; the M3 analysis must be reviewed before running")
    manifest_path = runtime / "n5k/processed/manifest_v1.csv"
    kept, ingredients = validate_manifest(manifest_path)
    reference = kept[kept.split == "test"]
    cuts = {"protein": np.quantile(reference.protein, [.2, .4, .6, .8]).tolist(),
            "mass": np.quantile(reference.mass, [1/3, 2/3]).tolist(),
            "brightness": np.quantile(reference.brightness, [1/3, 2/3]).tolist()}
    frames = {s: kept[kept.split == s].sort_index() for s in ("val", "test")}
    predictions, inputs = {}, [manifest_path, champion_path]
    for split, frame in frames.items():
        for model, prefix in MODELS.items():
            for seed in SEEDS:
                path = runtime / "P3/results/B" / f"{prefix}_s{seed}_{split}_pred.csv"
                predictions[(split, model, seed)] = align_predictions(
                    pd.read_csv(path, dtype={"dish_id": str}), frame.index, str(path))
                inputs.append(path)
    # All hard inputs validated before any output directory or statistics are created.
    output.mkdir(parents=True, exist_ok=True)
    names = {c: c.removeprefix("ingr_top30_").replace("_", " ") for c in ingredients}
    meta_path = manifest_path.with_name("manifest_meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("version") != "manifest_v1":
            raise ValueError("manifest_meta is not frozen manifest_v1")
        if set(meta.get("ingr_columns", [])) != set(ingredients):
            raise ValueError("manifest_meta ingredient columns differ from manifest")
        for split, count in kept.groupby("split").size().items():
            if meta.get("counts_keep", {}).get(split) != int(count):
                raise ValueError(f"manifest_meta count mismatch for {split}")
        names.update(dict(zip(meta["ingr_columns"], meta.get("ingr_names", []))))
        inputs.append(meta_path)
    rows, residuals, boots = [], [], []
    for split, frame in frames.items():
        masks = subgroup_masks(frame, cuts, ingredients)
        for model in MODELS:
            for seed in SEEDS:
                prediction = predictions[(split, model, seed)]
                for dimension, subgroup, mask in masks:
                    for target in TARGETS if dimension == "overall" else ("protein",):
                        record = dict(split=split, model=model, seed=seed, dimension=dimension,
                                      subgroup=subgroup, target=target,
                                      n_plates=int(frame.loc[mask, "plate_group"].nunique()))
                        record.update(metrics(frame.loc[mask, target], prediction.loc[mask, target]))
                        rows.append(record)
                err = prediction.protein - frame.protein
                residuals.append(pd.DataFrame({"dish_id": frame.index, "split": split, "model": model,
                    "seed": seed, "plate_group": frame.plate_group.to_numpy(),
                    "protein_true": frame.protein.to_numpy(), "protein_pred": prediction.protein.to_numpy(),
                    "signed_error": err.to_numpy(), "absolute_error": err.abs().to_numpy()}))
        for i, (dimension, subgroup, mask) in enumerate(masks):
            common = dict(split=split, dimension=dimension, subgroup=subgroup)
            if not mask.any():
                for seed in [*SEEDS, "family"]:
                    boots.append(dict(**common, seed=str(seed), n=0, n_plates=0, n_boot=1000,
                                      difference=np.nan, ci_low=np.nan, ci_high=np.nan,
                                      ci_degenerate_single_plate=False))
                continue
            values = {m: np.array([predictions[(split, m, s)].protein.to_numpy()[mask] for s in SEEDS]) for m in MODELS}
            b = paired_cluster_bootstrap(frame.protein.to_numpy()[mask], values["M1"], values["M3"],
                                         frame.plate_group.to_numpy()[mask], seed=20261207 + i + (split == "test") * 1000)
            base = {k: b[k] for k in ("n", "n_plates", "n_boot", "ci_degenerate_single_plate")}
            for j, seed in enumerate(SEEDS):
                boots.append(dict(**common, **base, seed=str(seed), difference=b["seed_differences"][j],
                                  ci_low=b["seed_ci_low"][j], ci_high=b["seed_ci_high"][j]))
            boots.append(dict(**common, **base, seed="family", difference=b["family_difference"],
                              ci_low=b["family_ci_low"], ci_high=b["family_ci_high"]))
    seed_rows = pd.DataFrame(rows)
    family = family_summary(seed_rows)
    bootstrap = pd.DataFrame(boots)
    for frame, suffix in [(seed_rows, "by_seed"), (family, "summary")]:
        frame[frame.dimension == "overall"].to_csv(output / f"overall_metrics_{suffix}.csv", index=False)
        frame[frame.dimension != "overall"].to_csv(output / f"subgroup_metrics_{suffix}.csv", index=False)
    pd.concat(residuals, ignore_index=True).to_csv(output / "residuals_by_seed.csv", index=False)
    bootstrap.to_csv(output / "paired_plate_bootstrap.csv", index=False)
    provenance = {"manifest_version": "manifest_v1", "models": MODELS, "seeds": SEEDS,
        "split_counts": {s: int(n) for s, n in kept.groupby("split").size().items()},
        "aggregation": "Mean and sample SD of seed-level metrics; no prediction averaging or ensemble",
        "selection": "P4 validation-selected M3 champion versus M1 reference; seeds 0/1/2; no P5 test-based promotion",
        "bootstrap": {"draws": 1000, "unit": "plate_group", "paired": "same draws for both models and all seeds",
                      "conditional_on_fixed_seeds": True, "interval": "2.5/97.5 percentile; unadjusted"},
        "inputs": [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs],
        "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prediction_interval_coverage": "See outputs/intervals (saved prediction calibration) and outputs/deployment (exact ONNX seed-0 calibration)"}
    save_json(output / "provenance.json", provenance)
    save_json(output / "bin_definitions.json", {"fit_split": "kept test (retrospective descriptive groups only)", "ties": "Equal values stay together; repeated boundaries can produce empty bins", "closure": "right", "internal_cuts": cuts,
                "outer_edges": ["-infinity", "+infinity"], "complexity": ["1", "2–3", "4–6", "7+"],
                "depth_holes": ">30% raw zero-valued depth pixels", "ingredients": names})
    save_json(output / "summary.json", {"overall": family[family.dimension == "overall"].to_dict("records"),
        "overall_paired_bootstrap": bootstrap[bootstrap.dimension == "overall"].to_dict("records"),
        "prediction_interval_coverage": provenance["prediction_interval_coverage"]})
    make_figures(output, family, bootstrap, frames, predictions, names)
    write_findings(output, family, bootstrap, cuts, provenance)
    print(f"Validated {len(predictions)} prediction CSVs; analyzed val={len(frames['val'])}, test={len(frames['test'])} dishes.")
    print(f"Outputs: {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/analysis")
    args = parser.parse_args()
    run(args.runtime.resolve(), args.output.resolve())
