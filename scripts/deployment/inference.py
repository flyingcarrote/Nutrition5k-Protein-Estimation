"""Offline P4 champion and RGB fallback inference for the P5 research demo.

M1 receives raw [0, 1] RGB: its ONNX export already includes normalisation,
target de-normalisation and the nonnegative output clamp. A1 receives ImageNet
normalised RGB, matching P2/src/predict_A.py. Neither path downloads weights.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import hashlib
import math
import os
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageOps


WORK_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = Path(os.environ.get("P5_RUNTIME", WORK_DIR / "runtime/merged")).expanduser()
DEFAULT_CALIBRATION = Path(os.environ.get("P5_CALIBRATION", WORK_DIR / "outputs/deployment/calibration.json")).expanduser()
PREPROCESSING_VERSION = "p5-rgb-bilinear224-height224-v1"
CHAMPION_RUN = "B_M3_rgbd-late_s0"
NUTRIENTS = ("calories", "mass", "fat", "carb", "protein")
UNITS = ("kcal", "g", "g", "g", "g")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required local artifact is missing: {path}")
    return json.loads(path.read_text())


def preprocess_rgb(source: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    """Whole-image bilinear resize; no crop. Return contiguous float32 NCHW."""
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            return preprocess_rgb(image)
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] not in (3, 4):
            raise ValueError("Image arrays must be uint8 RGB or RGBA with shape [H,W,3/4].")
        source = Image.fromarray(source)
    if not isinstance(source, Image.Image):
        raise ValueError("Choose an image before running the estimate.")
    if source.width < 1 or source.height < 1:
        raise ValueError("The image must have a non-empty width and height.")
    image = ImageOps.exif_transpose(source).convert("RGB")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / np.float32(255)
    return np.ascontiguousarray(rgb)


def normalize_for_ingredients(rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((rgb - MEAN) / STD, dtype=np.float32)


@dataclass(frozen=True)
class NutritionEstimate:
    values: dict[str, float]
    model_id: str
    # Only the matching M3 runtime receives a calibrated interval.
    protein_interval_g: tuple[float, float] | None = None
    interval_method: str | None = None


class NutritionBackend(Protocol):
    """Nutrition adapter boundary; ingredient probabilities remain a separate display.

    The RGB fallback consumes only RGB. The M3 implementation additionally
    requires its paired sensor height map and matching calibration contract.
    """

    def predict(self, rgb: np.ndarray, ingredient_probabilities: np.ndarray) -> NutritionEstimate: ...


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preprocess_height(source: np.ndarray | str | Path) -> np.ndarray:
    """Use the P1 cached, plate-referenced height224 map; never synthesize depth."""
    value = np.load(source, allow_pickle=False) if isinstance(source, (str, Path)) else np.asarray(source)
    if value.shape != (224, 224) or not np.issubdtype(value.dtype, np.number):
        raise ValueError("Depth must be the paired P1 numeric 224 x 224 height map.")
    if not np.isfinite(value).all() or (value < 0).any() or (value > 1).any():
        raise ValueError("The paired height map must contain finite values in [0, 1].")
    return np.ascontiguousarray(value[None, None], dtype=np.float32)


def conformal_quantile(scores, alpha: float = 0.1) -> float:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Calibration scores must be a nonempty finite nonnegative vector.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        raise ValueError("Too few calibration observations for a finite interval.")
    return float(np.sort(scores)[rank - 1])


def relative_interval(prediction: float, calibration: dict) -> tuple[float, float]:
    prediction = float(prediction)
    q = float(calibration["q_rel"])
    floor = float(calibration["floor_g"])
    if not all(math.isfinite(v) for v in (prediction, q, floor)) or prediction < 0 or q < 0 or floor <= 0:
        raise ValueError("Invalid prediction or interval calibration parameters.")
    half = q * max(prediction, floor)
    return max(0.0, prediction - half), prediction + half


def validate_calibration(calibration: dict, run_id: str, model_hash: str, metadata_hash: str,
                         manifest_hash: str) -> None:
    expected = {"model_id": run_id, "model_sha256": model_hash,
                "metadata_sha256": metadata_hash, "manifest_sha256": manifest_hash,
                "preprocessing_version": PREPROCESSING_VERSION,
                "calibration_split": "val", "n_cal": 277, "seed": 0}
    for key, value in expected.items():
        if calibration.get(key) != value:
            raise ValueError(f"Calibration {key} does not match this model/data contract; rerun deployment_validation.py.")
    if calibration.get("alpha") != 0.1 or calibration.get("floor_g") != 5.0:
        raise ValueError("Expected nominal 90% relative calibration with a 5 g scale floor.")
    relative_interval(0, calibration)


class OnnxNutritionBackend:
    def __init__(self, root: str | Path = DEFAULT_ROOT, run_id: str = "B_M1_rgb_s0",
                 calibration_path: str | Path | None = None):
        import onnxruntime as ort

        if run_id not in ("B_M1_rgb_s0", CHAMPION_RUN):
            raise ValueError("Only the supplied M1 fallback and P4 M3 seed-0 champion are supported.")
        root = Path(root)
        directory = root / "P3" / "results" / "B" / "onnx"
        self.metadata_path = directory / (run_id + ".json")
        self.model_path = directory / (run_id + ".onnx")
        self.metadata = read_json(self.metadata_path)
        self.requires_depth = run_id == CHAMPION_RUN
        self.input_names = ["rgb", "depth"] if self.requires_depth else ["rgb"]
        if self.metadata["output_columns"] != list(NUTRIENTS) or self.metadata["inputs"] != self.input_names:
            raise ValueError("Export input/output order does not match the deployment contract.")
        if self.metadata["run_id"] != run_id or self.metadata.get("units") != list(UNITS):
            raise ValueError("Export model identity or units do not match the deployment contract.")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Required local ONNX model is missing: {self.model_path}")
        self.model_sha256 = sha256_file(self.model_path)
        self.metadata_sha256 = sha256_file(self.metadata_path)
        self.calibration = None
        if calibration_path is not None:
            if not self.requires_depth:
                raise ValueError("The M3 calibration cannot be used for the RGB fallback.")
            self.calibration = read_json(Path(calibration_path))
            validate_calibration(self.calibration, run_id, self.model_sha256,
                                 self.metadata_sha256, sha256_file(root / "n5k/processed/manifest_v1.csv"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(self.model_path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        if [x.name for x in self.session.get_inputs()] != self.input_names:
            raise ValueError("ONNX inputs do not match the recorded contract.")

    def predict(self, rgb: np.ndarray, ingredient_probabilities: np.ndarray,
                height: np.ndarray | str | Path | None = None) -> NutritionEstimate:
        # Ingredient scores are displayed separately; neither M1 nor M3 consumes them.
        del ingredient_probabilities
        if rgb.shape != (1, 3, 224, 224) or rgb.dtype != np.float32 or not np.isfinite(rgb).all() or (rgb < 0).any() or (rgb > 1).any():
            raise ValueError("RGB input must be float32 [1, 3, 224, 224] in [0, 1].")
        feed = {"rgb": rgb}
        if self.requires_depth:
            if height is None:
                raise ValueError("M3 requires a paired sensor height map; use M1 for an ordinary photograph.")
            feed["depth"] = preprocess_height(height)
        elif height is not None:
            raise ValueError("RGB fallback does not accept a depth input.")
        output = self.session.run([self.metadata["output"]], feed)[0]
        if output.shape != (1, len(NUTRIENTS)) or not np.isfinite(output).all() or (output < 0).any():
            raise ValueError("The nutrition model returned invalid predictions.")
        values = dict(zip(NUTRIENTS, map(float, output[0])))
        interval = relative_interval(values["protein"], self.calibration) if self.calibration is not None else None
        return NutritionEstimate(values, model_id=self.metadata["run_id"], protein_interval_g=interval,
                                 interval_method="nominal 90% relative conformal; ONNX seed 0; validation-only residuals"
                                 if interval is not None else None)


class PhotoEstimator:
    """Load local models once and reuse them for uploaded photos or examples."""

    def __init__(self, root: str | Path = DEFAULT_ROOT,
                 nutrition_backend: NutritionBackend | None = None,
                 calibration_path: str | Path = DEFAULT_CALIBRATION):
        import torch
        from torch import nn
        from torchvision.models import resnet50

        torch.set_num_threads(2)
        self.root = Path(root).absolute()
        directory = self.root / "P2" / "results" / "A"
        selection = read_json(directory / "selection.json")
        self.ingredient_run = selection["deployment_run"]
        if self.ingredient_run != "A_A1_resnet50_s0":
            raise ValueError("P5 expects the frozen P2 A1 seed-0 deployment selection.")
        self.ingredient_record = read_json(directory / f"{self.ingredient_run}.json")
        self.columns = self.ingredient_record["columns"]
        self.thresholds = np.asarray(self.ingredient_record["thresholds"], dtype=np.float32)
        if len(self.columns) != 30 or self.thresholds.shape != (30,):
            raise ValueError("P2 requires exactly 30 ordered labels and thresholds.")
        vocab_path = self.root / "P2" / "n5k" / "processed" / "top30_vocab.csv"
        with vocab_path.open(newline="") as handle:
            vocabulary = list(csv.DictReader(handle))
        # P1 names the human-readable field 'name'; tolerate older 'ingredient'.
        self.names = {row["column"]: row.get("name") or row.get("ingredient")
                      or row["column"].replace("ingr_top30_", "").replace("_", " ")
                      for row in vocabulary}
        if set(self.columns) != set(self.names):
            raise ValueError("P2 vocabulary and checkpoint columns disagree.")
        checkpoint = directory / f"{self.ingredient_run}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Required local A1 checkpoint is missing: {checkpoint}")
        # weights=None is essential: no pretrained downloads during inference.
        self.ingredient_model = resnet50(weights=None)
        self.ingredient_model.fc = nn.Linear(self.ingredient_model.fc.in_features, 30)
        self.ingredient_model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.ingredient_model.eval()
        self.nutrition = nutrition_backend if nutrition_backend is not None else OnnxNutritionBackend(self.root)
        self.champion = OnnxNutritionBackend(self.root, CHAMPION_RUN, calibration_path)
        self.examples = {x["dish_id"]: x for x in sample_dishes(self.root, count=4)}

    def predict(self, source: Image.Image | np.ndarray | str | Path) -> dict:
        """Arbitrary uploaded image: RGB fallback, with no M3 interval attached."""
        return self._predict(source, self.nutrition)

    def predict_example(self, dish_id: str) -> dict:
        """Champion mode only accepts a fixed sample ID with its own paired depth."""
        if not isinstance(dish_id, str) or dish_id not in self.examples:
            raise ValueError("Choose one of the fixed held-out examples for M3 depth inference.")
        sample = self.examples[dish_id]
        result = self._predict(sample["image_path"], self.champion, sample["depth_path"])
        result["example_id"] = dish_id
        return result

    def _predict(self, source, backend, height=None) -> dict:
        import torch

        rgb = preprocess_rgb(source)
        with torch.inference_mode():
            logits = self.ingredient_model(torch.from_numpy(normalize_for_ingredients(rgb)))
            probabilities = logits.sigmoid().numpy()[0]
        if probabilities.shape != (30,) or not np.isfinite(probabilities).all():
            raise ValueError("The ingredient model returned invalid scores.")
        nutrition = (backend.predict(rgb, probabilities.copy(), height=height) if height is not None
                     else backend.predict(rgb, probabilities.copy()))
        ingredients = [
            {"column": column, "name": self.names[column], "probability": float(probability),
             "threshold": float(threshold), "present": bool(probability >= threshold)}
            for column, probability, threshold in zip(self.columns, probabilities, self.thresholds)
        ]
        return {
            "nutrition": nutrition.values,
            "units": dict(zip(NUTRIENTS, UNITS)),
            "ingredients": ingredients,
            "protein_interval_g": nutrition.protein_interval_g,
            "interval_method": nutrition.interval_method,
            "models": {"nutrition": nutrition.model_id, "ingredients": self.ingredient_run},
            "mode": "champion_rgbd" if height is not None else "rgb_fallback",
            "nominal_coverage": 0.9 if nutrition.protein_interval_g is not None else None,
            "status": "P4 champion · RGB + paired sensor depth" if height is not None
                      else "RGB fallback · uploaded photo has no sensor depth",
            "interval_note": "Empirical interval calibrated on 277 validation dishes. Calibration reused model-selection data; repeated plate scans and new domains limit coverage guarantees."
                             if nutrition.protein_interval_g is not None
                             else "No calibrated interval for the RGB fallback. M3 intervals require its paired depth input.",
            "conditions": "Trained on Nutrition5k overhead cafeteria plate images; estimates may not generalize to other foods or camera views.",
            "ingredient_role": "A1 scores are displayed separately and do not change M1 or M3 nutrition estimates.",
        }


def sample_dishes(root: str | Path = DEFAULT_ROOT, count: int = 2) -> list[dict]:
    """First available kept test dishes by ID, from distinct plates, fixed by data."""
    root = Path(root)
    with (root / "n5k" / "processed" / "manifest_v1.csv").open(newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: row["dish_id"])
    selected, plates = [], set()
    for row in rows:
        plate = row.get("plate_group", row["dish_id"])
        path = root / "n5k" / row["rgb_path"]
        depth = root / "n5k" / row["height_path"]
        if row["split"] != "test" or int(float(row["keep"])) != 1 or plate in plates or not path.is_file() or not depth.is_file():
            continue
        selected.append({"dish_id": row["dish_id"], "image_path": str(path),
                         "depth_path": str(depth), "model_mode": "champion_rgbd",
                         "ground_truth": {key: float(row[key]) for key in NUTRIENTS}})
        plates.add(plate)
        if len(selected) == count:
            break
    if len(selected) < count:
        raise FileNotFoundError(f"Need {count} existing test images from distinct plates; found {len(selected)}.")
    return selected


def smoke_test(root: str | Path = DEFAULT_ROOT) -> dict:
    """Run real models and check two fixed photos against saved test predictions."""
    root = Path(root)
    estimator = PhotoEstimator(root)
    with (root / "P3/results/B/B_M1_rgb_s0_test_pred.csv").open(newline="") as handle:
        nutrition_reference = {row["dish_id"]: row for row in csv.DictReader(handle)}
    with (root / "P3/results/B/B_M3_rgbd-late_s0_test_pred.csv").open(newline="") as handle:
        champion_reference = {row["dish_id"]: row for row in csv.DictReader(handle)}
    with (root / "P2/results/A/A_A1_resnet50_s0_test_probs.csv").open(newline="") as handle:
        ingredient_reference = {row["dish_id"]: row for row in csv.DictReader(handle)}
    results = []
    for sample in sample_dishes(root, count=2):
        prediction = estimator.predict(sample["image_path"])
        dish_id = sample["dish_id"]
        nutrient_differences = {key: abs(prediction["nutrition"][key] - float(nutrition_reference[dish_id][key]))
                               for key in NUTRIENTS}
        nutrient_difference = max(nutrient_differences.values())
        ingredient_difference = max(abs(row["probability"] - float(ingredient_reference[dish_id][row["column"]]))
                                    for row in prediction["ingredients"])
        # P3's saved CSVs used CUDA float16 autocast (train_B.predict); the
        # deployment graph runs float32. Tolerances are in physical units,
        # not a claim of bit-exact equivalence to those mixed-precision CSVs.
        tolerances = dict(zip(NUTRIENTS, [0.5, 0.5, 0.05, 0.05, 0.05]))
        if any(nutrient_differences[key] > tolerances[key] for key in NUTRIENTS) or ingredient_difference > 0.001:
            raise AssertionError(f"{dish_id}: predictions differ from saved results "
                                 f"(nutrition={nutrient_difference}, ingredients={ingredient_difference}).")
        champion = estimator.predict_example(dish_id)
        champion_diff = {key: abs(champion["nutrition"][key] - float(champion_reference[dish_id][key])) for key in NUTRIENTS}
        if champion["protein_interval_g"] is None or champion["mode"] != "champion_rgbd":
            raise AssertionError("M3 example did not produce its calibrated interval.")
        if any(not np.isclose(champion["nutrition"][key], float(champion_reference[dish_id][key]),
                              atol=0.5 if key in ("calories", "mass") else 0.1, rtol=.005) for key in NUTRIENTS):
            raise AssertionError("M3 example differs from its saved prediction beyond FP32/FP16 tolerance.")
        results.append({"dish_id": dish_id, "ground_truth": sample["ground_truth"],
                        "prediction": prediction, "champion_prediction": champion,
                        "champion_abs_difference_vs_saved": champion_diff, "max_abs_difference_vs_saved": {
                            "nutrition_raw_units": nutrient_difference,
                            "ingredient_probability": ingredient_difference},
                        "nutrition_abs_difference_vs_saved": nutrient_differences})
    return {"status": "passed", "samples": results, "network_required": False,
            "nutrition_comparison_tolerance": tolerances,
            "comparison_note": "Saved P3 predictions used CUDA float16 autocast; this ONNX inference uses CPU float32."}
