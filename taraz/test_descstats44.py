#!/usr/bin/env python3
"""Guard for Plan-2 step 44: classic descriptive statistics.

Differential probing against MathWorks' Descriptive Statistics
function list found range, mad, geomean, harmmean, trimmean,
zscore and moment all undefined, so a real MATLAB statistics
script died at the first call.  Witness: the documented location
example x = [ones(1,6) 100] gives geomean 1.9307, harmmean
1.1647, mean 15.1429, median 1 and trimmean(x,25) 1; trimmean's
k = n*(percent/100)/2 rounds to the nearest integer by default
(documented k = 9.9 -> 10) and 'floor' rounds it down.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source

X = "[ones(1,6) 100]"


def val(src, name="x"):
    return run_source(src).env[name]


def env(src):
    return run_source(src).env


class TestDocumentedLocation(unittest.TestCase):
    def test_location_example(self):
        e = env(f"x = {X}; g = geomean(x); h = harmmean(x);"
                "t = trimmean(x, 25);")
        self.assertAlmostEqual(e["g"][0, 0], 1.9307, places=4)
        self.assertAlmostEqual(e["h"][0, 0], 1.1647, places=4)
        self.assertAlmostEqual(e["t"][0, 0], 1.0, places=12)

    def test_trimmean_rounding_flags(self):
        # k = 7*25/200 = 0.875: round -> 1 trimmed each end,
        # floor -> 0, weighted -> fractional boundary weights
        self.assertAlmostEqual(
            val(f"x = trimmean({X}, 25, 'floor');")[0, 0],
            106.0 / 7.0, places=12)
        self.assertAlmostEqual(
            val(f"x = trimmean({X}, 25, 'weighted');")[0, 0],
            17.625 / 5.25, places=12)
        self.assertAlmostEqual(
            val("x = trimmean(1:10, 20);")[0, 0], 5.5, places=12)


class TestRangeMad(unittest.TestCase):
    def test_range_dims_and_nan(self):
        e = env("A = [1 5 3; 2 2 9]; r = range(A);"
                "r2 = range(A, 2); ra = range(A, 'all');")
        self.assertTrue(np.array_equal(e["r"], [[1, 3, 6]]))
        self.assertTrue(np.array_equal(e["r2"], [[4], [7]]))
        self.assertEqual(e["ra"][0, 0], 8.0)
        self.assertTrue(np.isnan(
            val("x = range([1 NaN 4]);")[0, 0]))
        self.assertEqual(
            val("x = range([1 NaN 4], 'omitnan');")[0, 0], 3.0)

    def test_mad_flags(self):
        self.assertAlmostEqual(
            val("x = mad([1 2 10]);")[0, 0], 34.0 / 9.0, places=12)
        self.assertAlmostEqual(
            val("x = mad([1 2 10], 1);")[0, 0], 1.0, places=12)
        e = env("A = [1 10; 2 20; 10 30]; m = mad(A);"
                "m1 = mad(A, 1); m2 = mad(A, 0, 2);")
        self.assertAlmostEqual(e["m"][0, 1], 20.0 / 3.0, places=12)
        self.assertAlmostEqual(e["m1"][0, 1], 10.0, places=12)
        self.assertEqual(e["m2"].shape, (3, 1))
        self.assertTrue(np.isnan(val("x = mad([1 NaN 3]);")[0, 0]))
        self.assertAlmostEqual(
            val("x = mad([1 NaN 3], 0, 'omitnan');")[0, 0],
            1.0, places=12)
        with self.assertRaises(EvalError):
            val("x = mad([1 2 3], 2);")


class TestGeoHarmMean(unittest.TestCase):
    def test_geomean_forms(self):
        self.assertAlmostEqual(
            val("x = geomean([2 8]);")[0, 0], 4.0, places=12)
        e = env("A = [2 3; 8 27]; g = geomean(A);"
                "g2 = geomean(A, 2); ga = geomean(A, 'all');")
        self.assertTrue(np.allclose(e["g"], [[4, 9]]))
        self.assertTrue(np.allclose(e["g2"], [[math.sqrt(6)],
                                              [math.sqrt(216)]]))
        self.assertAlmostEqual(e["ga"][0, 0], 1296.0 ** 0.25,
                               places=10)
        self.assertEqual(val("x = geomean([0 5]);")[0, 0], 0.0)
        self.assertTrue(np.isnan(
            val("x = geomean([2 NaN]);")[0, 0]))
        self.assertAlmostEqual(
            val("x = geomean([2 NaN 8], 'omitnan');")[0, 0],
            4.0, places=12)
        # extreme scale stays finite through the log form
        x = val("x = geomean([1e200 1e200]);")[0, 0]
        self.assertAlmostEqual(x / 1e200, 1.0, places=12)
        # negative pair: exp(mean(log)) is the negative root
        x = val("x = geomean([-2 -8]);")[0, 0]
        self.assertAlmostEqual(complex(x), -4.0, places=10)

    def test_harmmean_forms(self):
        self.assertAlmostEqual(
            val("x = harmmean([1 2 4]);")[0, 0], 12.0 / 7.0,
            places=12)
        e = env("A = [1 2; 2 2]; h = harmmean(A);"
                "h2 = harmmean(A, 2); ha = harmmean(A, 'all');")
        self.assertTrue(np.allclose(e["h"], [[4.0 / 3.0, 2.0]]))
        self.assertTrue(np.allclose(e["h2"], [[4.0 / 3.0], [2.0]]))
        self.assertAlmostEqual(e["ha"][0, 0], 4.0 / 2.5, places=12)
        self.assertEqual(val("x = harmmean([0 5]);")[0, 0], 0.0)
        self.assertAlmostEqual(
            val("x = harmmean([1 NaN 1], 'omitnan');")[0, 0],
            1.0, places=12)
        x = val("x = harmmean([1e-200 1e-200]);")[0, 0]
        self.assertAlmostEqual(x / 1e-200, 1.0, places=12)


class TestTrimmean(unittest.TestCase):
    def test_dims_nan_and_errors(self):
        e = env("A = [1 100; 2 2; 3 3; 4 4; 5 5];"
                "t = trimmean(A, 40); t2 = trimmean(A, 40, 2);"
                "ta = trimmean(A, 40, 'all');")
        self.assertTrue(np.allclose(e["t"], [[3.0, 4.0]]))
        self.assertEqual(e["t2"].shape, (5, 1))
        self.assertAlmostEqual(e["t2"][0, 0], 50.5, places=12)
        self.assertTrue(np.isfinite(e["ta"][0, 0]))
        self.assertAlmostEqual(
            val("x = trimmean([1 2 NaN 100], 50, 'omitnan');")[0, 0],
            2.0, places=12)
        self.assertAlmostEqual(
            val("x = trimmean([3 1 2], 0);")[0, 0], 2.0, places=12)
        with self.assertRaises(EvalError):
            val("x = trimmean([1 2 3], 101);")
        with self.assertRaises(EvalError):
            val("x = trimmean([1 2 3], -5);")
        with self.assertRaises(EvalError):
            val("x = trimmean([1 2 3], 10, 'bogus');")


class TestZscoreMoment(unittest.TestCase):
    def test_zscore_forms(self):
        e = env("[z, mu, sg] = zscore([1 2 3]);")
        self.assertTrue(np.allclose(e["z"], [[-1, 0, 1]]))
        self.assertEqual(e["mu"][0, 0], 2.0)
        self.assertEqual(e["sg"][0, 0], 1.0)
        e = env("[z, mu, sg] = zscore([1 2 3], 1);")
        self.assertAlmostEqual(e["sg"][0, 0], math.sqrt(2.0 / 3.0),
                               places=12)
        self.assertAlmostEqual(e["z"][0, 0], -math.sqrt(1.5),
                               places=12)
        e = env("A = [1 10; 2 20; 3 30]; z = zscore(A);"
                "z2 = zscore(A, 0, 2);")
        self.assertTrue(np.allclose(e["z"],
                                    [[-1, -1], [0, 0], [1, 1]]))
        self.assertTrue(np.allclose(
            e["z2"], [[-1 / math.sqrt(2), 1 / math.sqrt(2)]] * 3))
        # constant data standardises to zero, not NaN
        self.assertTrue(np.array_equal(
            val("x = zscore([5 5 5]);"), [[0, 0, 0]]))
        z = val("x = zscore([1 NaN 3], 0, 'omitnan');")
        self.assertTrue(np.allclose(z[0, [0, 2]],
                                    [-1 / math.sqrt(2)] * 1 +
                                    [1 / math.sqrt(2)]))
        self.assertTrue(np.isnan(z[0, 1]))

    def test_moment_forms(self):
        self.assertAlmostEqual(
            val("x = moment([1 2 3], 1);")[0, 0], 0.0, places=12)
        self.assertAlmostEqual(
            val("x = moment([1 2 3], 2);")[0, 0], 2.0 / 3.0,
            places=12)
        self.assertAlmostEqual(
            val("x = moment([1 2 4], 3);")[0, 0], 60.0 / 81.0,
            places=12)
        e = env("A = [1 10; 2 20; 3 30]; m = moment(A, 2);"
                "m2 = moment(A, 2, 2); ma = moment(A, 2, 'all');")
        self.assertTrue(np.allclose(e["m"], [[2.0 / 3.0, 200.0 / 3.0]]))
        self.assertEqual(e["m2"].shape, (3, 1))
        self.assertTrue(np.isfinite(e["ma"][0, 0]))
        self.assertAlmostEqual(
            val("x = moment([1 NaN 3], 2, 'omitnan');")[0, 0],
            1.0, places=12)
        with self.assertRaises(EvalError):
            val("x = moment([1 2 3], 0);")
        with self.assertRaises(EvalError):
            val("x = moment([1 2 3], 1.5);")


if __name__ == "__main__":
    unittest.main()
