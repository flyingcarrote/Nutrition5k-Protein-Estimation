"""Meaningful boundary tests for P4 runtime calibration and modality routing."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import (CHAMPION_RUN, PREPROCESSING_VERSION, OnnxNutritionBackend, PhotoEstimator,
                       conformal_quantile, preprocess_height, relative_interval, validate_calibration)


class CalibrationTests(unittest.TestCase):
    def test_finite_sample_quantile_uses_251st_of_277_not_interpolation(self):
        scores = np.arange(277, dtype=float)
        self.assertEqual(conformal_quantile(scores, 0.1), 250.0)

    def test_floor_applies_to_scale_not_prediction_and_lower_bound_clips(self):
        cal = {"q_rel": 0.6, "floor_g": 5}
        self.assertEqual(relative_interval(1.0, cal), (0.0, 4.0))
        self.assertEqual(relative_interval(10.0, cal), (4.0, 16.0))
        self.assertEqual(relative_interval(0.0, cal), (0.0, 3.0))

    def test_invalid_scores_and_parameters_fail_closed(self):
        for scores in ([], [-1], [np.nan], [[1, 2]]):
            with self.assertRaises(ValueError):
                conformal_quantile(scores)
        with self.assertRaises(ValueError):
            conformal_quantile([1])
        for prediction in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                relative_interval(prediction, {"q_rel": .6, "floor_g": 5})

    def test_calibration_cannot_cross_model_data_or_preprocessing_versions(self):
        cal = {"model_id": CHAMPION_RUN, "model_sha256": "weights", "metadata_sha256": "metadata",
               "manifest_sha256": "manifest", "preprocessing_version": PREPROCESSING_VERSION,
               "calibration_split": "val", "n_cal": 277, "seed": 0,
               "alpha": .1, "floor_g": 5., "q_rel": .6}
        validate_calibration(cal, CHAMPION_RUN, "weights", "metadata", "manifest")
        for key, replacement in (("model_id", "B_M1_rgb_s0"), ("model_sha256", "new"),
                                 ("manifest_sha256", "new"), ("preprocessing_version", "new"),
                                 ("calibration_split", "test"), ("seed", 1), ("q_rel", np.nan)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_calibration({**cal, key: replacement}, CHAMPION_RUN, "weights", "metadata", "manifest")


class DepthAndModeTests(unittest.TestCase):
    def test_height_contract_preserves_values_and_does_not_rescale_raw_depth(self):
        source = np.full((224, 224), .125, dtype=np.float16)
        height = preprocess_height(source)
        self.assertEqual(height.shape, (1, 1, 224, 224))
        self.assertEqual(height.dtype, np.float32)
        np.testing.assert_array_equal(height[0, 0], source)
        for invalid in (np.zeros((480, 640)), np.full((224, 224), 10000, np.uint16),
                        np.full((224, 224), np.nan), np.full((224, 224), -.1)):
            with self.assertRaises(ValueError):
                preprocess_height(invalid)

    def test_arbitrary_upload_and_allowlisted_example_use_distinct_backends(self):
        estimator = PhotoEstimator.__new__(PhotoEstimator)
        estimator.nutrition, estimator.champion = object(), object()
        estimator.examples = {"dish_known": {"image_path": "paired.png", "depth_path": "paired.npy"}}
        estimator._predict = Mock(return_value={})
        uploaded = object()
        estimator.predict(uploaded)
        estimator._predict.assert_called_once_with(uploaded, estimator.nutrition)
        estimator._predict.reset_mock()
        result = estimator.predict_example("dish_known")
        estimator._predict.assert_called_once_with("paired.png", estimator.champion, "paired.npy")
        self.assertEqual(result["example_id"], "dish_known")
        for bad in ("dish_unknown", "../../other.npy", None, {}):
            with self.assertRaises(ValueError):
                estimator.predict_example(bad)

    def test_champion_refuses_missing_depth_and_rgb_refuses_attached_depth(self):
        backend = OnnxNutritionBackend.__new__(OnnxNutritionBackend)
        backend.requires_depth = True
        rgb = np.zeros((1, 3, 224, 224), np.float32)
        with self.assertRaises(ValueError):
            backend.predict(rgb, np.empty(0))
        backend.requires_depth = False
        with self.assertRaises(ValueError):
            backend.predict(rgb, np.empty(0), np.zeros((224, 224)))


if __name__ == "__main__":
    unittest.main()
