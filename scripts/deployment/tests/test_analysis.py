"""Small invariants protecting alignment, aggregation, and dependence handling."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("p5_analysis", Path(__file__).resolve().parents[1] / "analysis.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def predictions(ids, protein):
    return pd.DataFrame({"dish_id": ids, **{k: protein for k in analysis.TARGETS}})


class AlignmentTests(unittest.TestCase):
    def test_permuted_predictions_join_by_id(self):
        aligned = analysis.align_predictions(predictions(["b", "a"], [12., 2.]), ["a", "b"])
        self.assertEqual(aligned.protein.tolist(), [2., 12.])
        self.assertEqual(analysis.metrics([1., 10.], aligned.protein)["mae"], 1.5)

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analysis.align_predictions(predictions(["a", "a"], [1., 2.]), ["a", "b"])

    def test_missing_and_extra_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "1 missing, 1 extra"):
            analysis.align_predictions(predictions(["a", "c"], [1., 2.]), ["a", "b"])

    def test_nan_prediction_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            analysis.align_predictions(predictions(["a"], [np.nan]), ["a"])


class StatisticalTests(unittest.TestCase):
    def test_pmae_is_ratio_of_means_and_zero_is_undefined(self):
        values = analysis.metrics([1., 9.], [2., 8.])
        self.assertEqual(values["pmae_pct"], 20.)
        self.assertEqual(values["signed_error"], 0.)
        self.assertTrue(np.isnan(analysis.metrics([0.], [2.])["pmae_pct"]))

    def test_family_metrics_do_not_average_predictions(self):
        # An ensemble predicts perfectly here, while each seed has MAE 2, 2, 0.
        rows = []
        for seed, pred in enumerate([0., 4., 2.]):
            rows.append(dict(split="test", model="M1", dimension="overall", subgroup="all",
                             target="protein", seed=seed, n_plates=1,
                             **analysis.metrics([2.], [pred])))
        row = analysis.family_summary(pd.DataFrame(rows)).iloc[0]
        self.assertAlmostEqual(row.mae_mean, 4/3)
        self.assertAlmostEqual(row.mae_sd, np.std([2., 2., 0.], ddof=1))

    def test_bootstrap_keeps_plate_together_and_pairs_seeds(self):
        y = np.zeros(4)
        # Every plate contributes equal positive/negative deltas: all group draws are zero.
        m1 = np.ones((3, 4))
        m3 = np.tile([0., 2., 0., 2.], (3, 1))
        result = analysis.paired_cluster_bootstrap(y, m1, m3, ["A", "A", "B", "B"], n_boot=1000)
        self.assertEqual(result["n_plates"], 2)
        self.assertEqual(result["family_ci_low"], 0.)
        self.assertEqual(result["family_ci_high"], 0.)
        self.assertEqual(result["seed_differences"], [0., 0., 0.])

    def test_bins_share_fixed_boundaries_and_preserve_ties(self):
        self.assertEqual(analysis.quantile_labels([0., 2., 2.1, 5., 99.], [2., 5.], "T").tolist(),
                         ["T1", "T1", "T2", "T2", "T3"])
        self.assertEqual(analysis.quantile_labels([1., 2., 2., 3.], [2., 2.], "T").tolist(),
                         ["T1", "T1", "T1", "T3"])


if __name__ == "__main__":
    unittest.main()
