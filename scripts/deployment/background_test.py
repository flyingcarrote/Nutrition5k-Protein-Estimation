"""Matched RGB background-removal sensitivity for final P4 champion M3 and M1.

Uses P1's actual fitted-plate food mask (>8 mm above plate, dilated 3 pixels).
It does not infer masks by thresholding the normalized model height input.
Only RGB changes: M3 receives exactly the same sensor height array in both arms.
This is a perturbation sensitivity experiment, not proof of background shortcuts.

Run from anywhere:
    python3 background_test.py --root runtime/merged --output outputs/background
    python3 background_test.py --limit 4 --output outputs/background_smoke
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

# Bound BLAS and ONNX CPU usage on machines shared with other experiments.
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_key, "2")

import numpy as np
from PIL import Image

from inference import DEFAULT_ROOT

HERE = Path(__file__).resolve().parent
NUTRIENTS = ("calories", "mass", "fat", "carb", "protein")
RUNS = {"M1": "B_M1_rgb_s0", "M3": "B_M3_rgbd-late_s0"}
SIZE = 224
LIMITATIONS = [
    "The evaluated cohort is the official kept test subset with usable raw sensor depth and RGB; missing raw files limit generalization to all 499 test dishes.",
    "The depth-derived mask may remove genuine food (thin food, holes, or imperfect plate fits) and may retain non-food pixels.",
    "Neutral-gray replacement introduces a distribution shift; changed errors are perturbation sensitivity, not conclusive evidence of background shortcuts.",
    "M3's depth channel remains unchanged, so this isolates RGB masking and does not remove background information carried by depth.",
    "One fixed seed-0 model per architecture is evaluated; plate-cluster bootstrap intervals reflect sampling uncertainty, not training-seed variability.",
    "Stored predictions were produced with CUDA mixed precision; fresh CPU ONNX predictions may differ slightly. Both perturbation arms use fresh ONNX inference.",
    "Interval sensitivity reuses the fixed P4 seed-0 calibration on fresh ONNX predictions; it is not the separately recalibrated deployment artifact. No calibration is fitted on masked/test data.",
    "The nominal 90% interval is not guaranteed under this artificial image shift, within a subgroup, or after selection on the same validation data used for calibration.",
]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = fieldnames or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_champion_calibration(path: Path) -> tuple[dict, dict]:
    champion = json.loads(path.read_text())
    if champion.get("config") != "B_M3_rgbd-late":
        raise ValueError("Background models must match the supplied P4 M3 champion.")
    matches = [x for x in champion["conformal"]["per_seed"] if x["seed"] == 0]
    if len(matches) != 1:
        raise ValueError("Exactly one seed-0 calibration record is required.")
    calibration = matches[0]
    if not all(np.isfinite(calibration[k]) for k in ("q_rel", "floor_g", "alpha")):
        raise ValueError("Calibration parameters must be finite.")
    if calibration["q_rel"] < 0 or calibration["floor_g"] <= 0 or not 0 < calibration["alpha"] < 1:
        raise ValueError("Invalid relative calibration parameters.")
    return champion, calibration


def relative_interval(prediction, calibration):
    predicted = np.asarray(prediction, dtype=np.float64)
    if not np.isfinite(predicted).all() or (predicted < 0).any():
        raise ValueError("Intervals require finite nonnegative predictions.")
    halfwidth = calibration["q_rel"] * np.maximum(predicted, calibration["floor_g"])
    return np.maximum(predicted - halfwidth, 0), predicted + halfwidth


def summarize_intervals(rows, calibration, n_boot, seed):
    part = [r for r in rows if r["model"] == "M3"]
    truth = np.asarray([r["true_protein"] for r in part])
    groups = np.asarray([r["plate_group"] for r in part], dtype=str)
    result = {"model_run": RUNS["M3"], "calibration_seed": 0,
              "nominal_coverage": 1 - calibration["alpha"], "q_rel": calibration["q_rel"],
              "floor_g": calibration["floor_g"], "n_calibration": calibration["n_cal"],
              "n_dishes": len(part), "calibration_origin": "P4 stored CUDA predictions, validation only",
              "scope": "Fixed P4 calibration on fresh CPU ONNX predictions; descriptive sensitivity under shift, not a coverage guarantee."}
    covers = {}
    for arm in ("original", "masked"):
        lo, hi = relative_interval([r[f"{arm}_protein"] for r in part], calibration)
        covers[arm] = (lo <= truth) & (truth <= hi)
        result[arm] = {"covered_dishes": int(covers[arm].sum()), "coverage": float(covers[arm].mean()),
                       "mean_width_g": float((hi-lo).mean()), "median_width_g": float(np.median(hi-lo))}
    _, inverse = np.unique(groups, return_inverse=True)
    k = int(inverse.max()+1)
    counts = np.bincount(inverse)
    deltas = covers["masked"].astype(float)-covers["original"].astype(float)
    summed = np.bincount(inverse, weights=deltas)
    draws = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    values = summed[draws].sum(axis=1)/counts[draws].sum(axis=1)
    result["coverage_change_percentage_points"] = float(deltas.mean()*100)
    result["coverage_change_percentage_points_95ci"] = (100*np.percentile(values, [2.5, 97.5])).tolist()
    result["bootstrap"] = {"method": "paired whole-plate percentile", "draws": n_boot, "seed": seed, "n_plates": k}
    return result


def import_depth_utils(root: Path):
    """Load the reviewed P1 helper without importing its torch-backed Dataset."""
    candidates = [root / "src/data/depth.py", root / "P3/src/data/depth.py"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"P1 depth.py missing under {root}; reconstruct the unified runtime first")
    spec = importlib.util.spec_from_file_location("p5_background_p1_depth", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def source_path(data_root: Path, row: dict, key: str) -> Path | None:
    value = str(row.get(key, "")).strip()
    if not value or value.lower() == "nan":
        return None
    path = Path(value)
    return path if path.is_absolute() else data_root / path


def mask_rgb(rgb: np.ndarray, food: np.ndarray, gray: float = 0.5) -> np.ndarray:
    """Return CHW float32, retaining food exactly and replacing the rest."""
    if rgb.shape != (3, *food.shape):
        raise ValueError(f"RGB/mask shape mismatch: {rgb.shape} vs {food.shape}")
    return np.where(food[None], rgb, np.float32(gray)).astype(np.float32)


def mask_flags(coverage: float, holes: float) -> list[str]:
    flags = []
    if coverage == 0:
        flags.append("empty_mask")
    elif coverage < 0.01:
        flags.append("less_than_1pct_food")
    if coverage > 0.70:
        flags.append("over_70pct_food")
    if holes > 0.30:
        flags.append("raw_depth_holes_over_30pct")
    return flags


def cluster_bootstrap_changes(true, original, masked, groups, n_boot=2000, seed=20261207):
    """Percentile CIs: resample whole plates, preserving each dish's pair.

    Both MAE and PMAE retain dish weighting. PMAE is MAE/mean(true)*100;
    consequently its denominator is resampled along with the plate clusters.
    """
    true, original, masked = (np.asarray(a, dtype=np.float64) for a in (true, original, masked))
    if not (len(true) == len(original) == len(masked) == len(groups)) or not len(true):
        raise ValueError("Nonempty, equally sized true/prediction/group arrays are required")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    _, inverse = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    k = int(inverse.max() + 1)
    counts = np.bincount(inverse)
    target_sums = np.bincount(inverse, weights=true)
    changes = np.abs(masked - true) - np.abs(original - true)
    change_sums = np.bincount(inverse, weights=changes)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, k, size=(n_boot, k))
    sampled_counts = counts[draw].sum(axis=1)
    sampled_targets = target_sums[draw].sum(axis=1)
    sampled_changes = change_sums[draw].sum(axis=1)
    mae_delta = sampled_changes / sampled_counts
    valid = sampled_targets > 0
    pmae_delta = sampled_changes[valid] / sampled_targets[valid] * 100
    return {
        "method": "paired plate-cluster percentile bootstrap, sampling plates with replacement",
        "n_bootstrap": int(n_boot), "seed": int(seed), "n_plate_clusters": k,
        "mae_change_95ci": np.percentile(mae_delta, [2.5, 97.5]).tolist(),
        "pmae_change_percentage_points_95ci": np.percentile(pmae_delta, [2.5, 97.5]).tolist() if len(pmae_delta) else None,
        "valid_pmae_resamples": int(valid.sum()),
        "caution": "One cluster cannot support a meaningful sampling-uncertainty interval." if k == 1 else None,
    }


def make_session(path: Path, threads: int):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def predict(session, model: str, rgb: np.ndarray, height: np.ndarray) -> np.ndarray:
    feed = {"rgb": np.ascontiguousarray(rgb[None], dtype=np.float32)}
    if model == "M3":
        feed["depth"] = np.ascontiguousarray(height[None, None], dtype=np.float32)
    value = np.asarray(session.run(None, feed)[0], dtype=np.float64).reshape(-1)
    if value.shape != (5,) or not np.isfinite(value).all():
        raise ValueError(f"Invalid {model} output: {value}")
    return value


def summarize_model(rows, model, n_boot, seed, atol, rtol):
    part = [r for r in rows if r["model"] == model]
    groups = [r["plate_group"] for r in part]
    result = {"n_dishes": len(part), "n_plates": len(set(groups)), "nutrients": {}}
    for nutrient in NUTRIENTS:
        true = np.array([r[f"true_{nutrient}"] for r in part])
        original = np.array([r[f"original_{nutrient}"] for r in part])
        masked = np.array([r[f"masked_{nutrient}"] for r in part])
        mae_o, mae_m = float(np.abs(original - true).mean()), float(np.abs(masked - true).mean())
        mean_true = float(true.mean())
        entry = {
            "unit": "kcal" if nutrient == "calories" else "g", "mean_true": mean_true,
            "original_mae": mae_o, "masked_mae": mae_m, "mae_change_masked_minus_original": mae_m - mae_o,
            "original_pmae_pct": mae_o / mean_true * 100 if mean_true > 0 else None,
            "masked_pmae_pct": mae_m / mean_true * 100 if mean_true > 0 else None,
            "pmae_change_percentage_points": (mae_m - mae_o) / mean_true * 100 if mean_true > 0 else None,
            "mean_absolute_prediction_change": float(np.abs(masked - original).mean()),
        }
        if nutrient == "protein":
            entry["paired_bootstrap"] = cluster_bootstrap_changes(true, original, masked, groups, n_boot, seed)
        result["nutrients"][nutrient] = entry
    aligned = [r for r in part if r.get("stored_protein") is not None]
    if aligned:
        fresh = np.array([r["original_protein"] for r in aligned])
        saved = np.array([r["stored_protein"] for r in aligned])
        diffs = np.abs(fresh - saved)
        passed = np.isclose(fresh, saved, atol=atol, rtol=rtol)
        result["stored_prediction_alignment"] = {
            "n_matched": len(aligned), "protein_abs_tolerance_g": atol, "relative_tolerance": rtol,
            "max_abs_protein_difference_g": float(diffs.max()), "mean_abs_protein_difference_g": float(diffs.mean()),
            "n_within_tolerance": int(passed.sum()), "n_outside_tolerance": int((~passed).sum()),
            "all_within_tolerance": bool(passed.all()),
            "comparison": "fresh CPU FP32 ONNX vs stored CUDA mixed-precision prediction; perturbation deltas use fresh ONNX in both arms",
            "max_abs_difference_by_nutrient": {
                n: float(max(abs(r[f"original_{n}"] - r[f"stored_{n}"]) for r in aligned)) for n in NUTRIENTS
            },
        }
    else:
        result["stored_prediction_alignment"] = {"n_matched": 0, "warning": "No stored prediction rows matched"}
    return result


def load_inputs(row, data_root, depth_lib, gray):
    with Image.open(source_path(data_root, row, "rgb_path")) as image:
        rgb = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32).transpose(2, 0, 1) / 255
    raw = depth_lib.read_depth_raw(source_path(data_root, row, "depth_path"))
    food = depth_lib.food_mask(raw, size=SIZE, dilate=3).astype(bool)
    height_path = source_path(data_root, row, "height_path")
    height = None
    height_source = "recomputed_from_raw_missing_cache"
    if height_path is not None and height_path.is_file():
        try:
            height = np.load(height_path, allow_pickle=False).astype(np.float32)
            if height.shape != (SIZE, SIZE):
                height = depth_lib.resize_float(height, SIZE)
            if not np.isfinite(height).all():
                raise ValueError("Nonfinite cached height")
            height_source = "cached_height224"
        except (OSError, ValueError, EOFError) as exc:
            height = None
            height_source = f"recomputed_from_raw_unreadable_cache_{type(exc).__name__}"
    if height is None:
        # P1's export uses float16 storage; reproduce that quantization as well.
        height = depth_lib.height_map(raw, SIZE).astype(np.float16).astype(np.float32)
    if height.shape != (SIZE, SIZE) or not np.isfinite(height).all():
        raise ValueError("Height map is not finite 224x224")
    return rgb, mask_rgb(rgb, food, gray), food, height, raw, height_source


def make_figures(rows, diagnostics, manifest_by_id, data_root, depth_lib, output, gray, interval_summary):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "p5-matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    used = [d for d in diagnostics if d["status"] == "included"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].hist([d["food_mask_coverage"] for d in used], bins=25, color="#347c96")
    axes[0].axvline(0.01, color="#bb4a3d", linestyle="--", label="1% / 70% diagnostic thresholds")
    axes[0].axvline(0.70, color="#bb4a3d", linestyle="--")
    axes[0].set(xlabel="Fraction of RGB retained as food", ylabel="Dishes", title="Mask coverage; all masks retained")
    axes[0].legend(fontsize=8)
    for model, color in [("M1", "#347c96"), ("M3", "#d38c45")]:
        part = [r for r in rows if r["model"] == model]
        axes[1].scatter([r["food_mask_coverage"] for r in part], [r["protein_ae_change"] for r in part], s=15, alpha=.65, label=model, color=color)
    axes[1].axhline(0, color="gray", linewidth=1)
    axes[1].set(xlabel="Fraction of RGB retained as food", ylabel="Masked − original protein absolute error (g)", title="Matched perturbation sensitivity")
    axes[1].legend()
    fig.savefig(output / "mask_diagnostics.png", dpi=160)
    plt.close(fig)

    # Select systematically: mask extremes/median and both models' largest shifts.
    ordered = sorted(used, key=lambda d: d["food_mask_coverage"])
    chosen = []
    def add(dish_id, reason):
        if dish_id not in [x[0] for x in chosen]:
            chosen.append((dish_id, reason))
    for d in ordered[:2]:
        add(d["dish_id"], "lowest mask coverage")
    add(ordered[len(ordered) // 2]["dish_id"], "median mask coverage")
    for d in ordered[-2:]:
        add(d["dish_id"], "highest mask coverage")
    for model in ("M3", "M1"):
        shifts = sorted([r for r in rows if r["model"] == model], key=lambda r: abs(r["masked_protein"] - r["original_protein"]), reverse=True)
        add(shifts[0]["dish_id"], f"largest {model} prediction shift")
    chosen = chosen[:7]
    lookup = {(r["dish_id"], r["model"]): r for r in rows}
    fig, axes = plt.subplots(len(chosen), 3, figsize=(10, 3.1 * len(chosen)), squeeze=False)
    gallery = []
    for i, (dish_id, reason) in enumerate(chosen):
        rgb, masked, food, _, _, _ = load_inputs(manifest_by_id[dish_id], data_root, depth_lib, gray)
        row = lookup[(dish_id, "M1")]
        axes[i, 0].imshow(rgb.transpose(1, 2, 0)); axes[i, 0].set_title(f"{dish_id}\nTrue protein {row['true_protein']:.1f} g")
        axes[i, 1].imshow(food, cmap="gray", vmin=0, vmax=1); axes[i, 1].set_title(f"Food mask {food.mean():.1%}\n{reason}")
        axes[i, 2].imshow(masked.transpose(1, 2, 0))
        labels = [f"{m}: {lookup[(dish_id,m)]['original_protein']:.1f} → {lookup[(dish_id,m)]['masked_protein']:.1f} g" for m in RUNS]
        axes[i, 2].set_title("Original → masked prediction\n" + "; ".join(labels))
        for axis in axes[i]:
            axis.axis("off")
        gallery.append({"dish_id": dish_id, "selection_reason": reason, "food_mask_coverage": float(food.mean())})
    fig.suptitle("Background perturbation: mask errors and distribution shift can change predictions", y=1.002, fontsize=12)
    fig.tight_layout()
    fig.savefig(output / "before_after_gallery.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    write_csv(output / "gallery_selection.csv", gallery)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    labels, colors = ["Original RGB", "Gray background"], ["#347c96", "#d38c45"]
    for ax, key, factor, ylabel in [(axes[0], "coverage", 100, "Empirical coverage (%)"),
                                     (axes[1], "mean_width_g", 1, "Mean interval width (g)")]:
        values = [interval_summary[arm][key]*factor for arm in ("original", "masked")]
        bars = ax.bar(labels, values, color=colors, width=.6)
        ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(values)*1.18)
    axes[0].axhline(90, color="#475569", linestyle="--", linewidth=1, label="90% nominal")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"M3 seed 0 · fixed P4 relative intervals · {interval_summary['n_dishes']} paired dishes")
    fig.savefig(output / "interval_sensitivity.png", dpi=180)
    plt.close(fig)


def run(args) -> int:
    root, output = Path(args.root).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data_root = root / "n5k"
    manifest = read_csv(data_root / "processed/manifest_v1.csv")
    test = [r for r in manifest if r.get("split") == "test" and str(r.get("keep", "1")) in ("1", "1.0", "True", "true")]
    if not test:
        raise ValueError("Manifest has no kept official test rows")
    if len({r["dish_id"] for r in test}) != len(test):
        raise ValueError("Duplicate dish IDs in kept test manifest.")
    diagnostics, eligible = [], []
    for r in test:
        missing = []
        for key, label in [("depth_path", "raw_depth_missing"), ("rgb_path", "rgb_missing")]:
            p = source_path(data_root, r, key)
            if p is None or not p.is_file():
                missing.append(label)
        d = {"dish_id": r["dish_id"], "plate_group": r.get("plate_group") or r["dish_id"], "status": "excluded" if missing else "pending", "reason": ";".join(missing), "raw_depth_missing": int("raw_depth_missing" in missing), "rgb_missing": int("rgb_missing" in missing)}
        diagnostics.append(d)
        if not missing:
            eligible.append(r)
    d_by_id = {d["dish_id"]: d for d in diagnostics}
    summary = {
        "status": "running", "root": str(root), "manifest": str(data_root / "processed/manifest_v1.csv"),
        "official_test_dishes": len(test), "available_raw_and_rgb_dishes": len(eligible),
        "raw_depth_missing_dishes": sum(d["raw_depth_missing"] for d in diagnostics),
        "rgb_missing_dishes": sum(d["rgb_missing"] for d in diagnostics),
        "requested_limit": args.limit, "models": list(RUNS), "threads": args.threads,
        "mask_method": "P1 food_mask(raw, size=224, dilate=3): >8 mm above fitted plate plane; sensor holes and eroded support follow P1 exactly",
        "intervention": {"rgb_background_value": args.gray, "rgb_scale": "float32 [0,1]", "m3_depth": "identical cached sensor height224 in original and masked arms; raw-derived fallback if cache missing"},
        "suspicious_masks": "Empty/<1%/>70% masks and >30% raw holes flagged, never excluded solely for those reasons",
        "interpretation": "Positive changes mean masking increased error; negative changes mean masking reduced error. Neither proves nor disproves shortcut learning.",
        "limitations": LIMITATIONS,
    }
    if not eligible:
        summary.update(status="unavailable", evaluated_dishes=0, reason="No test dishes have both raw sensor depth and RGB. Cannot apply the specified fitted-plate food mask.")
        write_csv(output / "per_dish.csv", [], ["dish_id", "model", "true_protein", "original_protein", "masked_protein"])
        write_csv(output / "mask_diagnostics.csv", diagnostics)
        write_csv(output / "excluded_dishes.csv", diagnostics)
        write_json(output / "summary.json", summary)
        print(summary["reason"], file=sys.stderr)
        return 2
    depth_lib, depth_path = import_depth_utils(root)
    champion_path = (args.champion or args.root / "P4/results/B/P4/champion.json").resolve()
    champion, calibration = load_champion_calibration(champion_path)
    summary["champion"] = {"model": champion["model"], "config": champion["config"],
                           "run_id": RUNS["M3"], "selection_rule": champion["rule"], "reference_run": RUNS["M1"]}
    summary["calibration_source"] = {"path": str(champion_path), "sha256": hashlib.sha256(champion_path.read_bytes()).hexdigest(),
                                     "seed": 0, "q_rel": calibration["q_rel"], "floor_g": calibration["floor_g"],
                                     "alpha": calibration["alpha"], "n_cal": calibration["n_cal"],
                                     "note": "Seed-0 quantile; never the across-seed mean. Frozen for both perturbation arms."}
    summary["manifest_sha256"] = hashlib.sha256((data_root / "processed/manifest_v1.csv").read_bytes()).hexdigest()
    summary["depth_helper"] = str(depth_path)
    summary["depth_helper_sha256"] = hashlib.sha256(depth_path.read_bytes()).hexdigest()
    summary["mask_parameters"] = {key: getattr(depth_lib, key, None) for key in ("FOOD_HEIGHT_M", "SUPPORT_MIN_M", "PLANE_KEEP_M", "PLANE_ITERS", "EDGE_ERODE_PX")}
    selected = eligible[:args.limit] if args.limit else eligible
    for r in eligible[len(selected):]:
        d_by_id[r["dish_id"]].update(status="not_run_limit", reason="smoke_limit")
    sessions, stored = {}, {}
    summary["model_artifacts"] = {}
    for model, run_id in RUNS.items():
        model_path = root / "P3/results/B/onnx" / f"{run_id}.onnx"
        sessions[model] = make_session(model_path, args.threads)
        p = root / "P3/results/B" / f"{run_id}_test_pred.csv"
        saved_rows = read_csv(p)
        stored[model] = {r["dish_id"]: r for r in saved_rows}
        if len(stored[model]) != len(saved_rows) or set(stored[model]) != {r["dish_id"] for r in test}:
            raise ValueError(f"{run_id} stored predictions do not uniquely match kept test IDs.")
        if not np.isfinite([[float(r[n]) for n in NUTRIENTS] for r in saved_rows]).all():
            raise ValueError(f"{run_id} stored predictions contain nonfinite values.")
        summary["model_artifacts"][model] = {"run_id": run_id, "onnx_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                                            "saved_predictions_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    per_dish = []
    start = time.monotonic()
    for i, row in enumerate(selected):
        dish_id = row["dish_id"]
        d = d_by_id[dish_id]
        try:
            rgb, masked, food, height, raw, height_source = load_inputs(row, data_root, depth_lib, args.gray)
            coverage, holes = float(food.mean()), float((raw == 0).mean())
            flags = mask_flags(coverage, holes)
            # Compute both models before adding a dish, ensuring identical matched cohorts.
            outputs = {model: (predict(session, model, rgb, height), predict(session, model, masked, height)) for model, session in sessions.items()}
            d.update(status="included", food_mask_coverage=coverage, raw_hole_ratio=holes, suspicious_mask_flags=";".join(flags), height_source=height_source)
            for model, (original, changed) in outputs.items():
                item = {"dish_id": dish_id, "plate_group": d["plate_group"], "model": model, "food_mask_coverage": coverage, "raw_hole_ratio": holes, "suspicious_mask_flags": ";".join(flags), "height_source": height_source}
                reference = stored[model].get(dish_id)
                for j, nutrient in enumerate(NUTRIENTS):
                    truth = float(row[nutrient])
                    item.update({f"true_{nutrient}": truth, f"original_{nutrient}": float(original[j]), f"masked_{nutrient}": float(changed[j]), f"stored_{nutrient}": float(reference[nutrient]) if reference else None})
                item.update(original_protein_ae=abs(item["original_protein"] - item["true_protein"]), masked_protein_ae=abs(item["masked_protein"] - item["true_protein"]))
                item["protein_ae_change"] = item["masked_protein_ae"] - item["original_protein_ae"]
                if model == "M3":
                    for arm in ("original", "masked"):
                        lo, hi = relative_interval(item[f"{arm}_protein"], calibration)
                        item.update({f"{arm}_protein_lower": float(lo), f"{arm}_protein_upper": float(hi),
                                     f"{arm}_protein_covered": bool(lo <= item["true_protein"] <= hi),
                                     f"{arm}_protein_interval_width": float(hi-lo)})
                per_dish.append(item)
        except (OSError, ValueError, RuntimeError, EOFError) as exc:
            d.update(status="excluded", reason="input_or_inference_error", error=f"{type(exc).__name__}: {exc}")
            print(f"Excluded {dish_id}: {d['error']}", flush=True)
        if (i + 1) % 20 == 0 or i + 1 == len(selected):
            print(f"Background test {i+1}/{len(selected)}; included {len(per_dish)//2}; elapsed {time.monotonic()-start:.1f}s", flush=True)
            write_csv(output / "per_dish.csv", per_dish)
            write_csv(output / "mask_diagnostics.csv", diagnostics)
    included = [d for d in diagnostics if d["status"] == "included"]
    excluded = [d for d in diagnostics if d["status"] == "excluded"]
    write_csv(output / "per_dish.csv", per_dish)
    write_csv(output / "mask_diagnostics.csv", diagnostics)
    write_csv(output / "excluded_dishes.csv", excluded, list(dict.fromkeys(k for d in diagnostics for k in d)))
    summary.update(status="complete" if not args.limit else "smoke_only", evaluated_dishes=len(included), excluded_dishes=len(excluded), not_run_due_to_limit=len(eligible)-len(selected), elapsed_seconds=time.monotonic()-start)
    if not included:
        summary.update(status="unavailable", reason="No eligible samples could be processed; inspect excluded_dishes.csv")
        write_json(output / "summary.json", summary)
        return 2
    coverage = np.array([d["food_mask_coverage"] for d in included])
    summary["mask_quality"] = {
        "coverage_min_median_max": [float(coverage.min()), float(np.median(coverage)), float(coverage.max())],
        "empty_mask_dishes": int((coverage == 0).sum()), "below_1pct_dishes": int((coverage < .01).sum()),
        "above_70pct_dishes": int((coverage > .70).sum()),
        "raw_holes_over_30pct_dishes": sum(d["raw_hole_ratio"] > .30 for d in included),
        "all_flagged_masks_remain_in_primary_analysis": True,
        "height_input_sources": {source: sum(d["height_source"] == source for d in included) for source in sorted({d["height_source"] for d in included})},
    }
    summary["results"] = {model: summarize_model(per_dish, model, args.bootstrap, args.seed, args.alignment_atol, args.alignment_rtol) for model in RUNS}
    summary["results"]["M3"]["interval_sensitivity"] = summarize_intervals(per_dish, calibration, args.bootstrap, args.seed)
    # Descriptive cohort comparison makes availability selection visible.
    included_ids = {d["dish_id"] for d in included}
    summary["cohort_comparison"] = {}
    for label, group in [("all_kept_test", test), ("evaluated", [r for r in test if r["dish_id"] in included_ids]), ("not_evaluated", [r for r in test if r["dish_id"] not in included_ids])]:
        cohort = {"n": len(group), "n_plates": len({r["plate_group"] for r in group}),
                  "mean_true_protein_g": float(np.mean([float(r["protein"]) for r in group])) if group else None,
                  "mean_true_mass_g": float(np.mean([float(r["mass"]) for r in group])) if group else None,
                  "stored_seed0_metrics": {}}
        for model in RUNS:
            truth = np.asarray([float(r["protein"]) for r in group])
            predicted = np.asarray([float(stored[model][r["dish_id"]]["protein"]) for r in group])
            mae = float(np.abs(predicted-truth).mean()) if len(group) else None
            cohort["stored_seed0_metrics"][model] = {"protein_mae_g": mae,
                "protein_pmae_pct": mae / float(truth.mean())*100 if len(group) and truth.mean() > 0 else None,
                "mean_signed_error_g": float((predicted-truth).mean()) if len(group) else None}
        summary["cohort_comparison"][label] = cohort
    write_json(output / "summary.json", summary)
    if not args.no_figures:
        make_figures(per_dish, diagnostics, {r["dish_id"]: r for r in test}, data_root, depth_lib, output, args.gray,
                     summary["results"]["M3"]["interval_sensitivity"])
    print(json.dumps({"status": summary["status"], "evaluated_dishes": len(included), "output": str(output)}, indent=2))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/background")
    parser.add_argument("--champion", type=Path, help="P4 champion record (default: under --root)")
    parser.add_argument("--limit", type=int, default=0, help="Process the first N eligible dishes only (smoke test; 0 means full available cohort)")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--gray", type=float, default=.5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--alignment-atol", type=float, default=.10, help="Absolute protein comparison tolerance in grams vs stored CUDA AMP predictions")
    parser.add_argument("--alignment-rtol", type=float, default=.005, help="Relative protein comparison tolerance vs stored CUDA AMP predictions")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    if args.limit < 0 or args.threads < 1 or args.bootstrap < 1 or not 0 <= args.gray <= 1:
        parser.error("limit >= 0, threads/bootstrap >= 1, and gray in [0,1] are required")
    return args


if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Background experiment unavailable: {exc}", file=sys.stderr)
        raise SystemExit(2)
