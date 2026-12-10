"""Small numerical and missing-data safeguards; no model loading or training."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "background_test.py"
SPEC = importlib.util.spec_from_file_location("background_test", SCRIPT)
background = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(background)


class BackgroundTest(unittest.TestCase):
    def test_foreground_is_exactly_retained(self):
        rgb = np.arange(12, dtype=np.float32).reshape(3, 2, 2) / 12
        mask = np.array([[True, False], [False, True]])
        before = rgb.copy()
        masked = background.mask_rgb(rgb, mask)
        np.testing.assert_array_equal(masked[:, mask], rgb[:, mask])
        np.testing.assert_array_equal(masked[:, ~mask], np.full((3, 2), .5, dtype=np.float32))
        np.testing.assert_array_equal(rgb, before)

    def test_m3_sensor_input_is_identical_across_rgb_intervention(self):
        seen = []
        class Session:
            def run(self, outputs, feed):
                seen.append({key: value.copy() for key, value in feed.items()})
                return [np.ones((1, 5), dtype=np.float32)]
        rgb = np.zeros((3, 224, 224), dtype=np.float32)
        height = np.linspace(0, 1, 224*224, dtype=np.float32).reshape(224, 224)
        session = Session()
        background.predict(session, "M3", rgb, height)
        background.predict(session, "M3", np.full_like(rgb, .5), height)
        np.testing.assert_array_equal(seen[0]["depth"], seen[1]["depth"])
        self.assertFalse(np.array_equal(seen[0]["rgb"], seen[1]["rgb"]))

    def test_cluster_bootstrap_preserves_dish_weighting_and_pairs(self):
        # A plate has 2 dishes and B has 1. Every dish gains exactly 1 g error.
        value = background.cluster_bootstrap_changes([10, 10, 10], [10, 10, 10], [11, 11, 11], ["A", "A", "B"], n_boot=100)
        self.assertEqual(value["n_plate_clusters"], 2)
        np.testing.assert_allclose(value["mae_change_95ci"], [1, 1])
        np.testing.assert_allclose(value["pmae_change_percentage_points_95ci"], [10, 10])

    def test_identical_arms_have_zero_change(self):
        value = background.cluster_bootstrap_changes([1, 20, 50], [5, 18, 44], [5, 18, 44], ["A", "A", "B"], n_boot=100)
        self.assertEqual(value["mae_change_95ci"], [0., 0.])
        self.assertEqual(value["pmae_change_percentage_points_95ci"], [0., 0.])

    def test_unequal_plate_sizes_use_dish_weighted_error_and_resampled_target(self):
        # Seed 1's sole draw samples A then B. A has two dishes, B only one.
        value = background.cluster_bootstrap_changes([10, 20, 30], [10, 20, 30], [12, 22, 30], ["A", "A", "B"], n_boot=1, seed=1)
        np.testing.assert_allclose(value["mae_change_95ci"], [4 / 3, 4 / 3])
        np.testing.assert_allclose(value["pmae_change_percentage_points_95ci"], [100 * 4 / 60, 100 * 4 / 60])

    def test_empty_mask_is_flagged(self):
        self.assertIn("empty_mask", background.mask_flags(0., .2))
        self.assertIn("raw_depth_holes_over_30pct", background.mask_flags(.2, .5))

    def test_relative_interval_uses_floor_for_halfwidth_not_lower_bound(self):
        lo, hi = background.relative_interval([0, 2, 10], {"q_rel": .6, "floor_g": 5})
        np.testing.assert_allclose(lo, [0, 0, 4])
        np.testing.assert_allclose(hi, [3, 5, 16])
        with self.assertRaises(ValueError):
            background.relative_interval([np.nan], {"q_rel": .6, "floor_g": 5})

    def test_seed_zero_quantile_is_not_family_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "champion.json"
            path.write_text(json.dumps({"config": "B_M3_rgbd-late", "conformal": {
                "q_rel_mean": .9, "per_seed": [{"seed": 0, "q_rel": .6, "floor_g": 5, "alpha": .1}]}}))
            _, calibration = background.load_champion_calibration(path)
            self.assertEqual(calibration["q_rel"], .6)

    def test_interval_coverage_bootstrap_preserves_pairs(self):
        rows = [{"model": "M3", "plate_group": p, "true_protein": 10,
                 "original_protein": 10, "masked_protein": 1} for p in ["A", "A", "B"]]
        result = background.summarize_intervals(rows, {"q_rel": .1, "floor_g": 5, "alpha": .1, "n_cal": 277}, 100, 4)
        self.assertEqual(result["original"]["coverage"], 1)
        self.assertEqual(result["masked"]["coverage"], 0)
        self.assertEqual(result["coverage_change_percentage_points_95ci"], [-100., -100.])
        self.assertEqual(result["bootstrap"]["n_plates"], 2)

    def test_empty_height_cache_falls_back_to_raw_without_excluding_dish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (16, 16), color="red").save(root / "rgb.png")
            (root / "broken.npy").write_bytes(b"")
            row = {"rgb_path": "rgb.png", "depth_path": "depth.png", "height_path": "broken.npy"}
            helper = SimpleNamespace(
                read_depth_raw=lambda _: np.ones((16, 16), dtype=np.uint16),
                food_mask=lambda raw, size, dilate: np.ones((size, size), dtype=bool),
                height_map=lambda raw, size: np.full((size, size), .1234567, dtype=np.float32),
            )
            rgb, masked, _, height, _, source = background.load_inputs(row, root, helper, .5)
            self.assertEqual(source, "recomputed_from_raw_unreadable_cache_EOFError")
            self.assertEqual(float(height[0, 0]), float(np.float16(.1234567)))
            np.testing.assert_array_equal(rgb, masked)

    def test_no_raw_depth_emits_explicit_unavailable_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "merged"
            processed = root / "n5k/processed"
            processed.mkdir(parents=True)
            with (processed / "manifest_v1.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["dish_id", "split", "keep", "depth_path", "rgb_path"])
                writer.writeheader()
                writer.writerow(dict(dish_id="missing_dish", split="test", keep=1, depth_path="missing.png", rgb_path="missing_rgb.png"))
            output = Path(tmp) / "out"
            args = background.parse_args(["--root", str(root), "--output", str(output)])
            self.assertEqual(background.run(args), 2)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["status"], "unavailable")
            self.assertEqual(summary["raw_depth_missing_dishes"], 1)
            self.assertTrue((output / "excluded_dishes.csv").is_file())


if __name__ == "__main__":
    unittest.main()
