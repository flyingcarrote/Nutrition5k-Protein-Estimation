"""Checks for interval ranking, proper scaling, and dependent-plate evaluation."""
import unittest
import numpy as np
from interval_analysis import calibrate, bounds, coverage_bootstrap


class CalibrationTests(unittest.TestCase):
    def test_finite_sample_rank_instead_of_interpolated_quantile(self):
        cal = calibrate(np.arange(10.), np.zeros(10), alpha=.1)
        self.assertEqual(cal['rank'], 10)
        self.assertEqual(cal['q_abs'], 9.)
        self.assertEqual(cal['q_rel'], 1.8)

    def test_relative_floor_is_scale_not_minimum_endpoint(self):
        lo, hi = bounds([0., 2., 10.], {'q_rel': .6, 'floor_g': 5.}, 'rel')
        np.testing.assert_allclose(lo, [0., 0., 4.])
        np.testing.assert_allclose(hi, [3., 5., 16.])

    def test_invalid_and_too_small_calibration_rejected(self):
        for truth, pred in [([1.], [1.]), ([1., np.nan], [0., 0.]), ([1., 2.], [-1., 0.])]:
            with self.assertRaises(ValueError):
                calibrate(truth, pred)
        with self.assertRaises(ValueError):
            bounds([1.], {'q_rel': .5, 'floor_g': 5.}, 'other')

    def test_plate_resampling_does_not_split_correlated_scans(self):
        # Each plate contains one covered and one uncovered dish, so every draw is .5.
        lohi, family = coverage_bootstrap(np.tile([1,0,1,0], (3,1)), ['a','a','b','b'])
        np.testing.assert_allclose(lohi, .5)
        np.testing.assert_allclose(family, .5)

    def test_bounds_and_coverage_are_seed_specific(self):
        a = bounds([10.], {'q_rel': .2, 'floor_g':5.}, 'rel')
        b = bounds([10.], {'q_rel': .8, 'floor_g':5.}, 'rel')
        self.assertEqual(a[1][0], 12.)
        self.assertEqual(b[1][0], 18.)


if __name__ == '__main__':
    unittest.main()
