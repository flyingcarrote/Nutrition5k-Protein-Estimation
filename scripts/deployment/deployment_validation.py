"""Revalidate the exact CPU ONNX champion and calibrate its relative intervals.

Runs all 277 validation and 499 test dishes from manifest_v1. Fits residual
quantiles on validation only; test data are only used for evaluation. P4's
original seed-specific CUDA results are preserved and compared separately.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import numpy as np

from inference import (CHAMPION_RUN, DEFAULT_ROOT, NUTRIENTS, PREPROCESSING_VERSION,
                       OnnxNutritionBackend, conformal_quantile, preprocess_rgb,
                       relative_interval, sha256_file)

HERE = Path(__file__).resolve().parent
# Fixed before executing the full evaluation. Saved P3 values used CUDA FP16.
ABS_TOLERANCES = dict(zip(NUTRIENTS, [0.5, 0.5, 0.1, 0.1, 0.1]))
RELATIVE_TOLERANCE = 0.005


def read_rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def evaluate(y, lo, hi):
    y, lo, hi = map(np.asarray, (y, lo, hi))
    if len(y) == 0 or not np.isfinite(np.concatenate([y, lo, hi])).all() or (lo > hi).any():
        raise ValueError("Invalid interval evaluation inputs.")
    covered = (y >= lo) & (y <= hi)
    return {"n": len(y), "n_covered": int(covered.sum()), "coverage": float(covered.mean()),
            "mean_width_g": float((hi - lo).mean()), "median_width_g": float(np.median(hi - lo))}


def run(root: Path, output: Path, p4: Path):
    began = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "n5k/processed/manifest_v1.csv"
    kept = [r for r in read_rows(manifest_path) if int(r["keep"]) == 1 and r["split"] in ("train", "val", "test")]
    if len({r["dish_id"] for r in kept}) != len(kept):
        raise ValueError("Duplicate retained manifest IDs.")
    frames = {s: sorted((r for r in kept if r["split"] == s), key=lambda x: x["dish_id"]) for s in ("train", "val", "test")}
    if {s: len(v) for s, v in frames.items()} != {"train": 2355, "val": 277, "test": 499}:
        raise ValueError("Unexpected frozen manifest counts.")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if {r["plate_group"] for r in frames[a]} & {r["plate_group"] for r in frames[b]}:
            raise ValueError("Plate groups overlap across frozen splits.")
    backend = OnnxNutritionBackend(root, CHAMPION_RUN)
    p4_path = p4 / "results/B/P4/champion.json"
    p4_record = json.loads(p4_path.read_text())
    if p4_record["config"] != "B_M3_rgbd-late":
        raise ValueError("P4 champion changed; review deployment before running.")
    p4_cal = next(x for x in p4_record["conformal"]["per_seed"] if x["seed"] == 0)
    predictions, alignment, timings, file_hashes = {}, {}, [], {}
    for split in ("val", "test"):
        saved_path = root / "P3/results/B" / f"{CHAMPION_RUN}_{split}_pred.csv"
        saved_rows = read_rows(saved_path)
        saved = {r["dish_id"]: r for r in saved_rows}
        expected = {r["dish_id"] for r in frames[split]}
        if len(saved) != len(saved_rows) or set(saved) != expected:
            raise ValueError(f"{split} P3 prediction IDs do not match the manifest.")
        file_hashes[str(saved_path.relative_to(root))] = sha256_file(saved_path)
        rows = []
        for i, row in enumerate(frames[split]):
            rgb_path, depth_path = (root / "n5k" / row[k] for k in ("rgb_path", "height_path"))
            start = time.perf_counter()
            result = backend.predict(preprocess_rgb(rgb_path), np.empty(0), height=depth_path)
            timings.append((time.perf_counter() - start) * 1000)
            rows.append({"dish_id": row["dish_id"], **result.values})
            if (i + 1) % 100 == 0 or i + 1 == len(frames[split]):
                print(f"{split}: {i + 1}/{len(frames[split])} exact ONNX predictions", flush=True)
        predictions[split] = rows
        write_rows(output / f"{split}_predictions.csv", rows)
        alignment[split] = {}
        for nutrient in NUTRIENTS:
            actual = np.array([x[nutrient] for x in rows])
            reference = np.array([float(saved[x["dish_id"]][nutrient]) for x in rows])
            if not np.isfinite(reference).all():
                raise ValueError("Saved predictions contain nonfinite values.")
            difference = np.abs(actual - reference)
            good = np.isclose(actual, reference, atol=ABS_TOLERANCES[nutrient], rtol=RELATIVE_TOLERANCE)
            alignment[split][nutrient] = {"n": len(rows), "absolute_tolerance": ABS_TOLERANCES[nutrient],
                                         "relative_tolerance": RELATIVE_TOLERANCE,
                                         "max_absolute_difference": float(difference.max()),
                                         "mean_absolute_difference": float(difference.mean()),
                                         "n_outside_tolerance": int((~good).sum()), "all_within_tolerance": bool(good.all())}
    yval = np.array([float(r["protein"]) for r in frames["val"]])
    pval = np.array([r["protein"] for r in predictions["val"]])
    residual = np.abs(yval - pval)
    alpha, floor = 0.1, 5.0
    calibration = {"model_id": CHAMPION_RUN, "seed": 0, "runtime": "ONNX Runtime CPU float32",
                   "model_sha256": backend.model_sha256, "metadata_sha256": backend.metadata_sha256,
                   "manifest_sha256": sha256_file(manifest_path), "preprocessing_version": PREPROCESSING_VERSION,
                   "calibration_split": "val", "n_cal": len(yval), "alpha": alpha,
                   "quantile_rank_1based": math.ceil((len(yval) + 1) * (1 - alpha)),
                   "q_abs": conformal_quantile(residual, alpha),
                   "q_rel": conformal_quantile(residual / np.maximum(pval, floor), alpha), "floor_g": floor,
                   "formula": "[max(0, p - q_rel * max(p, 5)), p + q_rel * max(p, 5)]",
                   "calibration_ids": [r["dish_id"] for r in frames["val"]],
                   "selection_data_reused": True,
                   "interpretation": "Nominal 90% empirical intervals; model selection and calibration share validation dishes, repeated scans form plate clusters, and relative form was recommended after P4 test-subgroup inspection. No unconditional or subgroup coverage guarantee is claimed.",
                   "created_utc": datetime.now(timezone.utc).isoformat()}
    intervals = []
    for row, pred in zip(frames["test"], predictions["test"]):
        y, p = float(row["protein"]), pred["protein"]
        lo, hi = relative_interval(p, calibration)
        la, ha = max(0, p - calibration["q_abs"]), p + calibration["q_abs"]
        intervals.append({"dish_id": row["dish_id"], "plate_group": row["plate_group"], "protein_true": y,
                          "protein_pred": p, "lo_rel": lo, "hi_rel": hi, "covered_rel": lo <= y <= hi,
                          "lo_abs": la, "hi_abs": ha, "covered_abs": la <= y <= ha})
    write_rows(output / "test_intervals.csv", intervals)
    ytest = np.array([r["protein_true"] for r in intervals])
    ptest = np.array([r["protein_pred"] for r in intervals])
    summaries = {kind: evaluate(ytest, [r[f"lo_{kind}"] for r in intervals], [r[f"hi_{kind}"] for r in intervals]) for kind in ("rel", "abs")}
    aligned = all(x["all_within_tolerance"] for split in alignment.values() for x in split.values())
    validation = {"status": "passed" if aligned else "failed", "model_id": CHAMPION_RUN, "seed": 0,
                  "n_val": len(yval), "n_test": len(ytest), "n_val_plates": len({r["plate_group"] for r in frames["val"]}),
                  "n_test_plates": len({r["plate_group"] for r in frames["test"]}), "network_required": False,
                  "intervals": summaries, "q_abs": calibration["q_abs"], "q_rel": calibration["q_rel"],
                  "protein_mae_g": float(np.abs(ytest - ptest).mean()),
                  "protein_pmae_pct": float(100 * np.abs(ytest - ptest).mean() / ytest.mean()),
                  "p4_saved_seed0": p4_cal,
                  "q_differences_vs_p4_seed0": {k: calibration[k] - p4_cal[k] for k in ("q_abs", "q_rel")},
                  "saved_prediction_alignment": alignment,
                  "comparison_note": "Saved P3 predictions use CUDA mixed precision. Deployment uses CPU FP32, so P5 calibrates the exact deployed runtime on the same 277 validation dishes and evaluates it on 499 test dishes. P4 three-seed metrics and q means are not deployment parameters.",
                  "interpretation": calibration["interpretation"],
                  "timing": {"quantity": "RGB decode/preprocess + cached height load + ONNX M3 prediction per dish; A1 excluded",
                             "n": len(timings), "mean_ms": float(np.mean(timings)), "median_ms": float(np.median(timings)),
                             "p95_ms": float(np.percentile(timings, 95)), "threads": 2,
                             "total_wall_seconds": time.perf_counter() - began,
                             "note": "Local sequential workload including first run; not a production-load benchmark."},
                  "provenance": {"manifest_sha256": calibration["manifest_sha256"], "model_sha256": backend.model_sha256,
                                 "metadata_sha256": backend.metadata_sha256, "p4_champion_sha256": sha256_file(p4_path),
                                 "prediction_input_sha256": file_hashes,
                                 "preprocessing_version": PREPROCESSING_VERSION}}
    save_json(output / "validation.json", validation)
    if not aligned:
        raise AssertionError("ONNX predictions outside the predeclared comparison tolerance; inspect validation.json before releasing calibration.")
    save_json(output / "calibration.json", calibration)
    print(json.dumps({"status": validation["status"], "q_rel": calibration["q_rel"], "intervals": summaries,
                      "protein_pmae_pct": validation["protein_pmae_pct"]}, indent=2))
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/deployment")
    parser.add_argument("--p4", type=Path, help="P4 handoff directory (default: under --root)")
    args = parser.parse_args()
    run(args.root, args.output, args.p4 or args.root / "P4")
    benchmark_demo(args.root, args.output)
    validate_http_routes(args.root, args.output)


def benchmark_demo(root: Path = DEFAULT_ROOT, output: Path = HERE / "outputs/deployment", repeats: int = 12):
    """Save actual held-out demo outputs and warm complete-pipeline timings.

    No uploaded user photograph is persisted. Timings include RGB preprocessing,
    A1 inference, M3 inference, interval calculation and result serialization to
    a Python dict; they exclude HTTP transfer/browser work and one-time loading.
    """
    from inference import PhotoEstimator, sample_dishes
    start = time.perf_counter()
    estimator = PhotoEstimator(root, calibration_path=output / "calibration.json")
    load_seconds = time.perf_counter() - start
    samples = sample_dishes(root, count=4)
    records = []
    for sample in samples:
        result = estimator.predict_example(sample["dish_id"])
        records.append({"dish_id": sample["dish_id"], "image_path": sample["image_path"],
                        "depth_path": sample["depth_path"], "ground_truth": sample["ground_truth"],
                        "prediction": result})
    save_json(output / "demo_samples.json", {"status": "passed", "source": "actual local inference using paired held-out RGB and cached sensor height",
                                             "selection": "first four available held-out dishes from distinct plates, sorted by dish_id",
                                             "samples": records})
    # Warm both routes before measuring repeated full requests.
    estimator.predict(samples[0]["image_path"])
    measurements = {"champion_rgbd": [], "rgb_fallback": []}
    for mode in measurements:
        for i in range(repeats):
            sample = samples[i % len(samples)]
            before = time.perf_counter()
            result = (estimator.predict_example(sample["dish_id"]) if mode == "champion_rgbd"
                      else estimator.predict(sample["image_path"]))
            elapsed = (time.perf_counter() - before) * 1000
            if result["mode"] != mode:
                raise AssertionError("Demo modality routing mismatch.")
            measurements[mode].append(elapsed)
    latency = {"model_load_seconds": load_seconds, "threads_per_engine": 2,
               "scope": "Warm sequential local pipeline: RGB decode/preprocess + A1 + nutrition model + interval/result dict; no HTTP or browser overhead; no production load",
               "sample_count": len(samples), "warmup": "four M3 sample requests and one M1 upload-route request before timing",
               "modes": {mode: {"n": len(vals), "mean_ms": float(np.mean(vals)), "median_ms": float(np.median(vals)),
                                "p95_ms": float(np.percentile(vals, 95)), "min_ms": min(vals), "max_ms": max(vals),
                                "measurements_ms": vals} for mode, vals in measurements.items()}}
    save_json(output / "latency.json", latency)
    return latency


def validate_http_routes(root: Path = DEFAULT_ROOT, output: Path = HERE / "outputs/deployment"):
    """Exercise real predictions through the HTTP handler without opening a port."""
    import base64
    from io import BytesIO
    import threading
    from types import SimpleNamespace
    from inference import PhotoEstimator, sample_dishes
    from web_demo import DemoHandler

    class MemorySocket:
        def __init__(self, raw):
            self.incoming, self.outgoing = BytesIO(raw), BytesIO()

        def makefile(self, mode, buffering=-1):
            return self.incoming

        def sendall(self, data):
            self.outgoing.write(data)

        def settimeout(self, value):
            pass

    samples = sample_dishes(root, 4)
    estimator = PhotoEstimator(root, calibration_path=output / "calibration.json")
    server = SimpleNamespace(server_address=("127.0.0.1", 7860),
                             examples={r["dish_id"]: r for r in samples},
                             estimator=estimator, inference_lock=threading.Lock())

    def call(payload):
        body = json.dumps(payload).encode()
        headers = ("POST /api/predict HTTP/1.1\r\nHost: 127.0.0.1:7860\r\n"
                   "Content-Type: application/json\r\nConnection: close\r\n"
                   f"Content-Length: {len(body)}\r\n\r\n").encode()
        sock = MemorySocket(headers + body)
        DemoHandler(sock, ("127.0.0.1", 12345), server)
        head, _, content = sock.outgoing.getvalue().partition(b"\r\n\r\n")
        return int(head.split()[1]), json.loads(content)

    example = samples[2]
    status, champion = call({"example_id": example["dish_id"]})
    if status != 200 or champion["mode"] != "champion_rgbd" or champion["protein_interval_g"] is None:
        raise AssertionError("Real champion HTTP route failed.")
    encoded = base64.b64encode(Path(example["image_path"]).read_bytes()).decode()
    status, fallback = call({"image_base64": encoded})
    if status != 200 or fallback["mode"] != "rgb_fallback" or fallback["protein_interval_g"] is not None:
        raise AssertionError("Upload route incorrectly retained champion depth or interval.")
    bad_status, _ = call({"example_id": example["dish_id"], "image_base64": encoded})
    if bad_status != 400:
        raise AssertionError("Mixed modalities were not rejected.")
    result = {"status": "passed", "checks": 3,
              "scope": "Actual A1/M1/M3 model predictions through in-memory HTTP request/response parsing; no listening socket or browser used",
              "example_id": example["dish_id"],
              "champion": {"model": champion["models"]["nutrition"], "protein_g": champion["nutrition"]["protein"],
                           "interval_g": champion["protein_interval_g"]},
              "same_image_uploaded_as_rgb": {"model": fallback["models"]["nutrition"], "protein_g": fallback["nutrition"]["protein"],
                                            "interval_g": fallback["protein_interval_g"]},
              "mixed_payload_status": bad_status}
    save_json(output / "http_integration.json", result)
    return result


if __name__ == "__main__":
    main()
