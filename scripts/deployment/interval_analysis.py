"""Final P5 interval audit and retrospective subgroup analysis.

Uses frozen saved P3 predictions, distinct from the CPU ONNX deployment validation.
All calibrations use validation only. No model retraining or test-based promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd

from inference import DEFAULT_ROOT

from analysis import (ROOT, MODELS, SEEDS, TARGETS, DIMENSIONS, align_predictions,
                      metrics, save_json, subgroup_masks, unique_ids, validate_manifest)

CAVEATS = [
    "The nominal level is 90%; reported coverage is empirical, not an unconditional finite-sample guarantee.",
    "The validation set was already used for early stopping and model selection, then reused for calibration.",
    "Repeated scans within plate groups are dependent; the calibration is dish-level, not a new cluster-conformal method.",
    "P4 recommended the relative variant after inspecting test subgroup outcomes; this is an exploratory post-hoc choice needing independent confirmation.",
    "Test-outcome quantiles define retrospective subgroups and cannot route an unknown meal at inference time.",
    "Bootstrap intervals resample whole test plates conditional on the fixed models/calibration; they do not include training or calibration uncertainty and are not multiplicity-adjusted.",
    "Saved P3 predictions used CUDA float16; the live CPU ONNX seed-0 model is evaluated and recalibrated separately in outputs/deployment.",
    "M1 intervals are a newly added P5 analytical reference; the uploaded-photo demo does not present them as validated phone-photo coverage.",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibrate(actual, predicted, alpha=.1, floor_g=5.):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if actual.ndim != 1 or actual.shape != predicted.shape or len(actual) < 1:
        raise ValueError("Calibration needs matching nonempty vectors")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Calibration values must be finite")
    if (actual < 0).any() or (predicted < 0).any() or not 0 < alpha < 1 or floor_g <= 0:
        raise ValueError("Calibration expects nonnegative protein, valid alpha and positive floor")
    n = len(actual)
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        raise ValueError("Calibration sample is too small for a finite quantile")
    residual = np.abs(actual - predicted)
    return dict(alpha=float(alpha), n_cal=n, rank=rank, floor_g=float(floor_g),
                q_abs=float(np.sort(residual)[rank - 1]),
                q_rel=float(np.sort(residual / np.maximum(predicted, floor_g))[rank - 1]))


def bounds(predicted, calibration, method):
    predicted = np.asarray(predicted, float)
    if predicted.ndim != 1 or not np.isfinite(predicted).all() or (predicted < 0).any():
        raise ValueError("Predictions must be a finite nonnegative vector")
    if method not in ("abs", "rel"):
        raise ValueError("Unknown interval method")
    q = float(calibration["q_" + method])
    if not np.isfinite(q) or q < 0:
        raise ValueError("Invalid calibration quantile")
    half = np.full_like(predicted, q) if method == "abs" else q * np.maximum(predicted, calibration["floor_g"])
    return np.maximum(predicted - half, 0.), predicted + half


def coverage_bootstrap(coverage_by_seed, groups, draws=1000, seed=20261208):
    """Dish-weighted coverage; complete test plates sampled in each paired draw."""
    coverage = np.asarray(coverage_by_seed, float)
    groups = np.asarray(groups)
    if coverage.ndim != 2 or coverage.shape[1] != len(groups) or len(groups) < 1:
        raise ValueError("Bootstrap needs matching seed by dish coverage and groups")
    if not np.isfinite(coverage).all() or ((coverage < 0) | (coverage > 1)).any():
        raise ValueError("Coverage values must be finite in [0,1]")
    _, inverse = np.unique(groups, return_inverse=True)
    n_groups = int(inverse.max() + 1)
    group_n = np.bincount(inverse, minlength=n_groups)
    group_sum = np.array([np.bincount(inverse, weights=row, minlength=n_groups) for row in coverage])
    counts = np.random.default_rng(seed).multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=draws)
    samples = (counts @ group_sum.T) / (counts @ group_n)[:, None]
    seed_bounds = np.quantile(samples, [.025, .975], axis=0)
    family = np.quantile(samples.mean(axis=1), [.025, .975])
    return seed_bounds, family


def audit_p4(p4, runtime, frames, output):
    """Validate every handoff prediction file and reproduce mean model-table metrics."""
    source = p4 / "results/B"
    audit_rows, cache = [], {}
    for path in sorted(source.glob("*_pred.csv")):
        match = re.fullmatch(r"(.+)_s(\d+)_(val|test)_pred\.csv", path.name)
        if not match:
            raise ValueError(f"Unexpected prediction filename: {path.name}")
        config, seed, split = match.group(1), int(match.group(2)), match.group(3)
        pred = align_predictions(pd.read_csv(path), frames[split].index, path.name)
        if (pred < 0).any().any():
            raise ValueError(f"Negative handoff prediction: {path.name}")
        cache[(config, seed, split)] = pred
        audit_rows.append(dict(file=path.name, n=len(pred), split=split, sha256=digest(path), valid=True))
    table_path = source / "P4/model_table.csv"
    table = pd.read_csv(table_path)
    checks = []
    for row in table.to_dict("records"):
        config = row["config"]
        seeds = range(int(row["seeds"]))
        for split in ("val", "test"):
            results = []
            for seed in seeds:
                key = config, seed, split
                if key not in cache:
                    path = runtime / "P3/results/B" / f"{config}_s{seed}_{split}_pred.csv"
                    cache[key] = align_predictions(pd.read_csv(path), frames[split].index, path.name)
                results.append({t: metrics(frames[split][t], cache[key][t]) for t in TARGETS})
            for target in TARGETS:
                key = f"{split}_{target}_PMAE"
                actual = float(np.mean([r[target]["pmae_pct"] for r in results]))
                difference = abs(actual - row[key])
                checks.append(dict(config=config, metric=key, observed=actual, supplied=row[key], absolute_difference=difference))
                if difference > 1e-8:
                    raise ValueError(f"P4 model table differs: {config} {key}: {difference}")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit_rows).to_csv(output / "prediction_file_audit.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "model_table_numeric_checks.csv", index=False)
    copy_names = ["champion.json", "champion_test_intervals.csv", "conformal_subgroups.csv", "model_table.csv", "model_table.md", "ablation.md", "m5_decomposition.json", "M0_summary.json"]
    copy_names += [p.name for p in (source / "P4").glob("ablation_*.csv")]
    copied = []
    for name in copy_names:
        path = source / "P4" / name
        if path.exists():
            shutil.copy2(path, output / name)
            copied.append(dict(name=name, sha256=digest(path)))
    audit = dict(status="passed", source=str(p4), prediction_csvs=len(audit_rows),
                 prediction_rows=sum(x["n"] for x in audit_rows), all_ids_exact=True,
                 duplicate_or_nonfinite_predictions=0, model_configurations=len(table),
                 reproduced_mean_PMAE_metrics=len(checks),
                 max_absolute_model_table_difference=max(x["absolute_difference"] for x in checks),
                 copied_handoff_artifacts=copied,
                 scope="Recomputed all five-target mean PMAE values for val/test; supplied bootstrap CI, latency, and model-selection rule are preserved with source attribution, not independently benchmarked here.")
    save_json(output / "integration_audit.json", audit)
    return audit


def aggregate(seed_rows, family_ci):
    records = []
    numerical = ["coverage", "mean_width_g", "median_width_g", "mae", "pmae_pct", "signed_error", "rmse"]
    for key, block in seed_rows.groupby(["model", "method", "dimension", "subgroup"], sort=False):
        if set(block.seed) != set(SEEDS) or len(block) != 3:
            raise ValueError(f"Incomplete interval seed family: {key}")
        record = dict(zip(["model", "method", "dimension", "subgroup"], key))
        record.update(split="test", n=int(block.n.iloc[0]), n_plates=int(block.n_plates.iloc[0]), n_seeds=3,
                      target_mean=float(block.target_mean.iloc[0]), small_n=bool(block.small_n.iloc[0]),
                      small_plates=bool(block.small_plates.iloc[0]), pmae_unstable=bool(block.pmae_unstable.iloc[0]))
        for column in numerical:
            record[column + "_mean"] = float(block[column].mean())
            record[column + "_sd"] = float(block[column].std(ddof=1))
        record["coverage_ci_low"], record["coverage_ci_high"] = map(float, family_ci[key])
        record["coverage_below_80"] = bool(record["coverage_mean"] < .8)
        records.append(record)
    result = pd.DataFrame(records)
    overall = result[result.dimension == "overall"].set_index(["model", "method"])
    result["pmae_over_1_5x_overall"] = [
        bool(r.pmae_pct_mean > 1.5 * overall.loc[(r.model, r.method), "pmae_pct_mean"])
        for r in result.itertuples()]
    return result


def plots(output, family):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    dimensions = [("protein_quintile", "Protein quintile"), ("protein_source", "Protein source"),
                  ("complexity", "Ingredient count"), ("mass_tertile", "Mass tertile"),
                  ("brightness_tertile", "Brightness tertile"), ("depth_holes", "Depth holes")]
    champion = family[family.model == "M3"]
    for metric, name, ylabel in [("coverage_mean", "coverage_by_subgroup.png", "Empirical coverage (%)"),
                                  ("mean_width_g_mean", "interval_width_by_subgroup.png", "Mean interval width (g)")]:
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
        for ax, (dimension, title) in zip(axes.flat, dimensions):
            part = champion[champion.dimension == dimension]
            labels = list(part.subgroup.drop_duplicates())
            x = np.arange(len(labels))
            for j, (method, color, label) in enumerate([("abs", "#8a9eb6", "Absolute"), ("rel", "#087f8c", "Relative")]):
                view = part[part.method == method].set_index("subgroup").reindex(labels)
                scale = 100 if metric == "coverage_mean" else 1
                ax.bar(x + (j - .5) * .36, view[metric] * scale, width=.34, color=color, label=label)
                if metric == "coverage_mean":
                    ax.errorbar(x + (j - .5) * .36, view[metric] * scale,
                                yerr=np.vstack([np.maximum(0, view[metric] - view.coverage_ci_low),
                                                np.maximum(0, view.coverage_ci_high - view[metric])]) * scale,
                                fmt="none", ecolor="#334155", capsize=2, lw=.8)
            if metric == "coverage_mean":
                ax.axhline(90, color="#bd583e", ls="--", lw=1, label="90% nominal")
                ax.set_ylim(0, 110)
            n = part[part.method == "rel"].set_index("subgroup").reindex(labels).n
            ax.set_xticks(x, [f"{label}\nn={int(count)}" for label, count in zip(labels, n)])
            ax.set_title(title, loc="left", weight="bold")
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=.15)
            ax.set_axisbelow(True)
        axes.flat[0].legend(frameon=False, fontsize=8)
        fig.suptitle("M3 final champion · per-seed calibration, mean of three seed metrics\n" +
                     ("95% test-plate bootstrap intervals; conditional on fixed models and calibration" if metric == "coverage_mean" else "Intervals calibrated on validation; saved P3 prediction backend"), fontsize=14)
        fig.savefig(output / name, dpi=180)
        plt.close(fig)


def findings(output, family, seed_rows, summary):
    lines = ["# P5 final interval analysis", "", "P4 selects M3 on validation. These results verify the saved P3/P4 predictions and calibrations; the live ONNX backend has a separate calibration and validation record.", "",
             "## Overall test results", "", "Mean ± sample SD of three per-seed metrics; this is not an ensemble and no calibration quantiles are averaged for inference.", "",
             "| Model | Interval | Test dishes | Coverage (%) | Mean width (g) |", "|---|---|---:|---:|---:|"]
    for row in family[family.dimension == "overall"].itertuples():
        lines.append(f"| {row.model} | {row.method} | {row.n} | {100*row.coverage_mean:.2f} ± {100*row.coverage_sd:.2f} | {row.mean_width_g_mean:.2f} ± {row.mean_width_g_sd:.2f} |")
    m3 = seed_rows[(seed_rows.model == "M3") & (seed_rows.seed == 0) & (seed_rows.dimension == "overall")].set_index("method")
    lines += ["", "## Exact seed-0 handoff", "",
              f"M3 seed 0 uses q_rel = {summary['champion_seed0_calibration']['q_rel']:.12f}, not the three-seed mean quantile. Relative interval = prediction ± q_rel × max(prediction, 5 g), with the lower bound clipped at zero.",
              f"Its measured coverage is {100*m3.loc['rel','coverage']:.2f}% and mean width {m3.loc['rel','mean_width_g']:.2f} g; these must not be confused with family mean coverage.", "", "## High-protein dishes", ""]
    for row in seed_rows[(seed_rows.model == "M3") & (seed_rows.seed == 0) & (seed_rows.dimension == "protein_quintile") & (seed_rows.subgroup == "Q5")].itertuples():
        lines.append(f"- M3 seed 0 {row.method}: Q5 n={row.n}, signed error {row.signed_error:+.2f} g, coverage {100*row.coverage:.1f}%, mean width {row.mean_width_g:.2f} g.")
    lines += ["", "## Known-limit flags", "", "limitations.csv lists every exploratory subgroup with mean PMAE >1.5× overall, mean coverage <80%, n<30 or fewer than 10 test plates. Low-protein PMAE can exceed 100% because its denominator is small. A flag is not evidence of a causal ingredient effect. No subgroup is excluded because of poor performance.", "", "## Interpretation limits", ""]
    lines += ["- " + note for note in CAVEATS]
    lines += ["", "## Reproducibility", "", "calibration_by_seed.csv contains validation-only quantiles and ranks. per_dish_intervals.csv contains all test bounds and coverage indicators. Subgroup tables report n, plate count, MAE/PMAE, signed error, coverage and interval width. summary.json records exact P4 comparisons and hashes. outputs/p4/integration_audit.json records all P4 prediction-file checks and model-table reproduction.", ""]
    (output / "findings.md").write_text("\n".join(lines))


def run(runtime, p4, output):
    manifest_path = runtime / "n5k/processed/manifest_v1.csv"
    kept, ingredients = validate_manifest(manifest_path)
    frames = {split: kept[kept.split == split].sort_index() for split in ("val", "test")}
    val, test = frames["val"], frames["test"]
    champion_path = p4 / "results/B/P4/champion.json"
    champion = json.loads(champion_path.read_text())
    if champion.get("config") != MODELS["M3"]:
        raise ValueError("P4 champion is no longer M3; review analysis before proceeding")
    audit = audit_p4(p4, runtime, frames, output.parent / "p4")
    cuts = {"protein": np.quantile(test.protein, [.2, .4, .6, .8]).tolist(),
            "mass": np.quantile(test.mass, [1/3, 2/3]).tolist(),
            "brightness": np.quantile(test.brightness, [1/3, 2/3]).tolist()}
    masks = subgroup_masks(test, cuts, ingredients)
    cals, intervals, predictions, input_paths = [], {}, {}, [manifest_path, champion_path]
    checks, dish_rows = [], []
    for model, prefix in MODELS.items():
        for seed in SEEDS:
            for split in ("val", "test"):
                path = runtime / "P3/results/B" / f"{prefix}_s{seed}_{split}_pred.csv"
                predictions[(model, seed, split)] = align_predictions(pd.read_csv(path), frames[split].index, path.name)
                input_paths.append(path)
            cal = calibrate(val.protein, predictions[(model, seed, "val")].protein)
            cal_record = dict(model=model, model_id=f"{prefix}_s{seed}", seed=seed,
                              source="P4 verified" if model == "M3" else "P5 reference calibration", **cal)
            cals.append(cal_record)
            if model == "M3":
                supplied = next(x for x in champion["conformal"]["per_seed"] if x["seed"] == seed)
                for field in ("q_abs", "q_rel", "alpha", "n_cal", "floor_g"):
                    diff = abs(cal[field] - supplied[field])
                    checks.append(dict(seed=seed, field=field, absolute_difference=diff))
                    if diff > 1e-10:
                        raise ValueError(f"P4 calibration mismatch: seed {seed} {field}")
            pred = predictions[(model, seed, "test")].protein.to_numpy()
            for method in ("abs", "rel"):
                lo, hi = bounds(pred, cal, method)
                cover = (test.protein.to_numpy() >= lo) & (test.protein.to_numpy() <= hi)
                intervals[(model, seed, method)] = dict(lo=lo, hi=hi, covered=cover, width=hi-lo)
                dish_rows.append(pd.DataFrame(dict(dish_id=test.index, plate_group=test.plate_group.to_numpy(),
                    split="test", model=model, seed=seed, method=method,
                    protein_true=test.protein.to_numpy(), protein_pred=pred,
                    lower_g=lo, upper_g=hi, width_g=hi-lo, covered=cover)))
    p4_interval_path = p4 / "results/B/P4/champion_test_intervals.csv"
    handed = unique_ids(pd.read_csv(p4_interval_path), "P4 seed-0 intervals")
    if set(handed.index) != set(test.index) or len(handed) != len(test):
        raise ValueError("P4 interval IDs differ from test manifest")
    handed = handed.loc[test.index]
    interval_differences = {}
    for method in ("abs", "rel"):
        for bound, field in [("lo", "lo_"+method), ("hi", "hi_"+method)]:
            diff = float(np.max(np.abs(intervals[("M3", 0, method)][bound] - handed[field].to_numpy())))
            interval_differences[field] = diff
            if diff > 1e-10:
                raise ValueError(f"P4 seed0 interval mismatch: {field}")
        if not np.array_equal(intervals[("M3", 0, method)]["covered"], handed["covered_"+method].to_numpy(dtype=bool)):
            raise ValueError(f"P4 coverage indicators differ: {method}")
    for name, actual in [("protein_true", test.protein.to_numpy()), ("protein_pred", predictions[("M3",0,"test")].protein.to_numpy())]:
        if not np.allclose(handed[name], actual, rtol=0, atol=1e-10):
            raise ValueError(f"P4 interval field mismatch: {name}")
    input_paths.append(p4_interval_path)
    rows, family_ci = [], {}
    for model in MODELS:
        for method in ("abs", "rel"):
            overall_pmae = {s: metrics(test.protein, predictions[(model,s,"test")].protein)["pmae_pct"] for s in SEEDS}
            for i, (dimension, subgroup, mask) in enumerate(masks):
                n, n_plates = int(mask.sum()), int(test.loc[mask, "plate_group"].nunique())
                cover = np.array([intervals[(model, s, method)]["covered"][mask] for s in SEEDS])
                if n:
                    seed_ci, fam_ci = coverage_bootstrap(cover, test.loc[mask, "plate_group"], seed=20261208+i)
                else:
                    seed_ci, fam_ci = np.full((2,3), np.nan), np.full(2, np.nan)
                family_ci[(model, method, dimension, subgroup)] = fam_ci
                for j, seed in enumerate(SEEDS):
                    pred = predictions[(model,seed,"test")].protein.to_numpy()[mask]
                    measure = metrics(test.protein.to_numpy()[mask], pred)
                    width = intervals[(model,seed,method)]["width"][mask]
                    coverage = float(cover[j].mean()) if n else np.nan
                    row = dict(split="test", model=model, seed=seed, method=method, dimension=dimension,
                               subgroup=subgroup, n_plates=n_plates, **measure,
                               coverage=coverage, mean_width_g=float(width.mean()) if n else np.nan,
                               median_width_g=float(np.median(width)) if n else np.nan,
                               coverage_ci_low=float(seed_ci[0,j]), coverage_ci_high=float(seed_ci[1,j]),
                               small_n=n<30, small_plates=n_plates<10,
                               coverage_below_80=bool(coverage<.8),
                               pmae_over_1_5x_overall=bool(measure["pmae_pct"] > 1.5*overall_pmae[seed]))
                    rows.append(row)
    seed_rows = pd.DataFrame(rows)
    family = aggregate(seed_rows, family_ci)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(dish_rows, ignore_index=True).to_csv(output / "per_dish_intervals.csv", index=False)
    pd.DataFrame(cals).to_csv(output / "calibration_by_seed.csv", index=False)
    for frame, suffix in [(seed_rows, "by_seed"), (family, "summary")]:
        frame[frame.dimension == "overall"].to_csv(output / f"overall_metrics_{suffix}.csv", index=False)
        frame[frame.dimension != "overall"].to_csv(output / f"subgroup_metrics_{suffix}.csv", index=False)
    limits = family[(family.dimension != "overall") & (family.coverage_below_80 | family.pmae_over_1_5x_overall | family.small_n | family.small_plates)]
    limits = limits.copy()
    limits["flag_reason"] = ["; ".join(name for name, flag in [
        ("coverage below 80%", row.coverage_below_80),
        ("PMAE above 1.5x overall", row.pmae_over_1_5x_overall),
        ("fewer than 30 dishes", row.small_n),
        ("fewer than 10 plates", row.small_plates)] if flag) for row in limits.itertuples()]
    limits["mitigation"] = [
        ("Collect more independent plates; avoid subgroup reliability claims. " if row.small_n or row.small_plates else "") +
        ("Validate recalibration on a fresh plate-disjoint labeled set. " if row.coverage_below_80 else "") +
        ("Report MAE in grams beside PMAE; inspect protein level and co-occurring ingredients; collect representative meals."
         if row.pmae_over_1_5x_overall else "")
        for row in limits.itertuples()]
    limits.to_csv(output / "limitations.csv", index=False)
    summary = dict(status="passed", backend="Frozen saved P3 predictions (CUDA float16); not live ONNX",
                   champion=champion["config"], nominal_coverage=.9,
                   champion_seed0_calibration=next(c for c in cals if c["model"]=="M3" and c["seed"]==0),
                   overall_family=family[family.dimension == "overall"].to_dict("records"),
                   overall_seed0=seed_rows[(seed_rows.dimension == "overall") & (seed_rows.seed == 0)].to_dict("records"),
                   split_counts={s:dict(dishes=int(len(f)), plates=int(f.plate_group.nunique())) for s,f in kept.groupby("split")},
                   audit=dict(p4_prediction_csvs=audit["prediction_csvs"], all_p4_ids_exact=True,
                              calibration_matches_P4=True, calibration_checks=checks,
                              seed0_intervals_match_P4=True, max_interval_bound_differences=interval_differences),
                   aggregation="Mean and sample SD of per-seed metrics; no ensemble; never use mean quantile for a single seed",
                   bootstrap=dict(draws=1000, unit="plate_group", seed=20261208, conditional_on_models_and_calibration=True,
                                  scope="Test coverage: each whole-plate resample is shared across all three seed predictions, then seed metrics are averaged"),
                   subgroup_definitions=dict(test_descriptive_cuts=cuts, small_n="n<30", small_plates="plates<10",
                                             error_flag="PMAE >1.5 times overall for the same model/method", coverage_flag="coverage <0.80"),
                   limitation_rows=len(limits), caveats=CAVEATS,
                   inputs=[dict(path=str(p.resolve()),sha256=digest(p)) for p in input_paths],
                   script_sha256=digest(Path(__file__)))
    save_json(output / "summary.json", summary)
    plots(output, family)
    findings(output, family, seed_rows, summary)
    print(json.dumps({"status":"passed", "P4_prediction_files":audit["prediction_csvs"],
                      "model_table_metrics_verified":audit["reproduced_mean_PMAE_metrics"],
                      "calibration_matches_P4":True, "subgroup_rows":len(seed_rows),
                      "output":str(output)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--p4", type=Path, help="P4 handoff directory (default: under --runtime)")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/intervals")
    args = parser.parse_args()
    run(args.runtime.resolve(), (args.p4 or args.runtime / "P4").resolve(), args.output.resolve())
