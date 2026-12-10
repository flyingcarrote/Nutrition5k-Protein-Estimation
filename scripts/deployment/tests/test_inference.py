"""Run with python -m unittest discover -s tests -p 'test_inference.py'."""
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import DEFAULT_ROOT, MEAN, STD, normalize_for_ingredients, preprocess_rgb, smoke_test


class PreprocessingTests(unittest.TestCase):
    def test_whole_plate_is_preserved_without_center_crop(self):
        pixels = np.zeros((80, 240, 3), np.uint8)
        pixels[:, :30, 0] = 255
        pixels[:, -30:, 2] = 255
        rgb = preprocess_rgb(Image.fromarray(pixels))
        self.assertEqual(rgb.shape, (1, 3, 224, 224))
        self.assertEqual(rgb.dtype, np.float32)
        self.assertTrue(rgb.flags.c_contiguous)
        self.assertGreater(float(rgb[0, 0, :, 0].mean()), 0.99)
        self.assertGreater(float(rgb[0, 2, :, -1].mean()), 0.99)
        self.assertGreaterEqual(float(rgb.min()), 0.0)
        self.assertLessEqual(float(rgb.max()), 1.0)

    def test_m1_input_is_raw_and_a1_normalization_is_separate(self):
        rgb = preprocess_rgb(Image.new("RGB", (31, 55), color=(255, 0, 128)))
        before = rgb.copy()
        normalized = normalize_for_ingredients(rgb)
        np.testing.assert_array_equal(rgb, before)
        np.testing.assert_allclose(normalized * STD + MEAN, rgb, atol=1e-7)
        np.testing.assert_allclose(rgb[0, :, 0, 0], [1.0, 0.0, 128 / 255], atol=1e-7)

    def test_grayscale_becomes_three_equal_channels(self):
        rgb = preprocess_rgb(Image.new("L", (40, 30), color=160))
        np.testing.assert_array_equal(rgb[0, 0], rgb[0, 1])
        np.testing.assert_array_equal(rgb[0, 1], rgb[0, 2])

    def test_float_or_nonimage_inputs_are_not_silently_rescaled(self):
        for invalid in [None, np.ones((12, 12, 3), dtype=np.float32), np.zeros((12, 12), dtype=np.uint8)]:
            with self.assertRaises(ValueError):
                preprocess_rgb(invalid)


@unittest.skipUnless((DEFAULT_ROOT / "P3/results/B/onnx/B_M1_rgb_s0.onnx").is_file(),
                     "Merged model artifacts are not prepared")
class SavedPredictionRegressionTests(unittest.TestCase):
    def test_real_models_match_saved_predictions_without_network(self):
        # Detect accidental pretrained/download calls while exercising real local weights.
        with mock.patch("socket.socket.connect", side_effect=AssertionError("Inference must stay offline")):
            result = smoke_test(DEFAULT_ROOT)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(len(result["samples"]), 2)
        for sample in result["samples"]:
            prediction = sample["prediction"]
            self.assertIsNone(prediction["protein_interval_g"])
            self.assertEqual(len(prediction["ingredients"]), 30)
            self.assertEqual(prediction["models"]["nutrition"], "B_M1_rgb_s0")
            self.assertEqual(prediction["mode"], "rgb_fallback")
            champion = sample["champion_prediction"]
            self.assertEqual(champion["models"]["nutrition"], "B_M3_rgbd-late_s0")
            self.assertEqual(champion["mode"], "champion_rgbd")
            self.assertIsNotNone(champion["protein_interval_g"])
            lo, hi = champion["protein_interval_g"]
            self.assertLessEqual(lo, champion["nutrition"]["protein"])
            self.assertGreaterEqual(hi, champion["nutrition"]["protein"])
            self.assertTrue(all(np.isfinite(value) and value >= 0 for value in prediction["nutrition"].values()))


if __name__ == "__main__":
    unittest.main()
