#!/usr/bin/env python3
"""Guard for Plan-2 step 43: outlier cleaning and smoothing.

Differential probing against MathWorks' documented forms found
isoutlier, filloutliers, rmoutliers, smoothdata, rescale and
standardizeMissing all undefined, so a real MATLAB data-cleaning
script died at the first call.  Witnesses are MathWorks' documented
examples: isoutlier([57 59 60 100 59 58 57 58 300 61 62 60 62 58 57])
flags exactly the 100 and the 300 (only the 300 under 'mean');
filloutliers(...,'nearest',OutlierLocations=detect) gives
[57 59 60 59 59 58 57 58 61 61 62 60 62 58 57]; rescale(1:5) is
[0 .25 .5 .75 1] and the magic(3) column example is reproduced;
standardizeMissing([2 NaN 5 3 -999 4 NaN],-999) turns -999 into NaN.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source

A = "[57 59 60 100 59 58 57 58 300 61 62 60 62 58 57]"


def val(src, name="x"):
    return run_source(src).env[name]


def env(src):
    return run_source(src).env


class TestIsoutlier(unittest.TestCase):
    def test_documented_median_and_mean(self):
        x = val(f"x = isoutlier({A});")
        self.assertEqual(x.dtype, bool)
        self.assertTrue(np.array_equal(
            x, [[0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]]))
        x = val(f"x = isoutlier({A}, 'mean');")
        self.assertTrue(np.array_equal(
            x, [[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]]))

    def test_thresholds_and_center(self):
        e = env(f"[tf, l, u, c] = isoutlier({A});")
        # median 59, median |dev| = 2, scaled MAD = 1.4826...*2
        self.assertAlmostEqual(e["c"][0, 0], 59.0)
        self.assertAlmostEqual(e["u"][0, 0] - 59.0,
                               3 * 2 * 1.482602218505602, places=12)
        self.assertAlmostEqual(59.0 - e["l"][0, 0],
                               3 * 2 * 1.482602218505602, places=12)
        e = env("[tf, l, u, c] = isoutlier([60 59 49 49 58 100 "
                "61 57 48 58]);")
        self.assertTrue(np.array_equal(
            e["tf"], [[0, 0, 0, 0, 0, 1, 0, 0, 0, 0]]))
        self.assertAlmostEqual(e["c"][0, 0], 58.0)

    def test_quartiles_percentiles_threshold_factor(self):
        # Q1=58, Q3=62 for A, bounds 52 and 68
        x = val(f"x = isoutlier({A}, 'quartiles');")
        self.assertEqual(int(np.sum(x)), 2)
        self.assertTrue(x[0, 3] and x[0, 8])
        x = val("x = isoutlier(1:10, 'percentiles', [10 90]);")
        self.assertTrue(np.array_equal(
            x, [[1, 0, 0, 0, 0, 0, 0, 0, 0, 1]]))
        # a huge threshold factor flags nothing
        x = val(f"x = isoutlier({A}, 'ThresholdFactor', 1000);")
        self.assertFalse(np.any(x))
        with self.assertRaises(EvalError):
            val("x = isoutlier([1 2 3], 'percentiles', [90 10]);")
        with self.assertRaises(EvalError):
            val("x = isoutlier([1 2 3], 'bogus');")

    def test_dim_matrix_and_nan(self):
        e = env("A = magic(5) + diag(200*ones(1,5));"
                "x = isoutlier(A, 2); y = isoutlier(A);")
        self.assertTrue(np.array_equal(e["x"], np.eye(5, dtype=bool)))
        self.assertTrue(np.array_equal(e["y"], np.eye(5, dtype=bool)))
        x = val("x = isoutlier([1 2 NaN 2 1 100]);")
        self.assertTrue(np.array_equal(
            x, [[0, 0, 0, 0, 0, 1]]))

    def test_grubbs_and_gesd(self):
        x = val(f"x = isoutlier({A}, 'grubbs');")
        self.assertTrue(x[0, 8])          # 300 first
        x = val("x = isoutlier([1 2 3 4 5 6 7 8 9 10], 'grubbs');")
        self.assertFalse(np.any(x))
        x = val("x = isoutlier([10 11 10 12 11 10 11 50 52], "
                "'gesd', 'MaxNumOutliers', 3);")
        self.assertTrue(np.array_equal(
            x, [[0, 0, 0, 0, 0, 0, 0, 1, 1]]))

    def test_moving_window(self):
        x = val("x = isoutlier([1 1 1 1 50 1 1 1 1], "
                "'movmedian', 5);")
        self.assertTrue(x[0, 4])
        self.assertEqual(int(np.sum(x)), 1)
        x = val("x = isoutlier([10 10 10 10 100 10 10 10 10], "
                "'movmean', [2 2], 'ThresholdFactor', 1);")
        self.assertTrue(x[0, 4])


class TestFillRmOutliers(unittest.TestCase):
    def test_documented_nearest_with_locations(self):
        x = val(f"A = {A}; detect = isoutlier(A);"
                "x = filloutliers(A, 'nearest', "
                "'OutlierLocations', detect);")
        self.assertTrue(np.array_equal(
            x, [[57, 59, 60, 59, 59, 58, 57, 58, 61, 61, 62, 60,
                 62, 58, 57]]))

    def test_fill_methods(self):
        base = f"A = {A}; "
        x = val(base + "x = filloutliers(A, 'center');")
        self.assertEqual((x[0, 3], x[0, 8]), (59.0, 59.0))
        x = val(base + "x = filloutliers(A, 0);")
        self.assertEqual((x[0, 3], x[0, 8]), (0.0, 0.0))
        x = val(base + "x = filloutliers(A, 'previous');")
        self.assertEqual((x[0, 3], x[0, 8]), (60.0, 58.0))
        x = val(base + "x = filloutliers(A, 'next');")
        self.assertEqual((x[0, 3], x[0, 8]), (59.0, 61.0))
        x = val(base + "x = filloutliers(A, 'linear');")
        self.assertEqual((x[0, 3], x[0, 8]), (59.5, 59.5))
        e = env(base + "[x, tf, l, u, c] = filloutliers(A, 'clip');")
        self.assertAlmostEqual(e["x"][0, 3], e["u"][0, 0])
        self.assertAlmostEqual(e["x"][0, 8], e["u"][0, 0])
        self.assertEqual(int(np.sum(e["tf"])), 2)

    def test_fill_spline_family_and_dim(self):
        x = val("x = filloutliers([1 2 100 4 5], 'pchip', "
                "'OutlierLocations', logical([0 0 1 0 0]));")
        self.assertAlmostEqual(x[0, 2], 3.0, places=10)
        x = val("x = filloutliers([1 2 100 4 5], 'spline', "
                "'OutlierLocations', logical([0 0 1 0 0]));")
        self.assertAlmostEqual(x[0, 2], 3.0, places=10)
        e = env("A = [1 100; 2 3; 3 4; 4 5; 5 6];"
                "[x, tf] = filloutliers(A, 'center', 1);")
        self.assertEqual(e["x"][0, 1], 5.0)   # median of column 2
        self.assertTrue(e["tf"][0, 1])

    def test_rmoutliers(self):
        e = env(f"[x, tf] = rmoutliers({A});")
        self.assertTrue(np.array_equal(
            e["x"], [[57, 59, 60, 59, 58, 57, 58, 61, 62, 60, 62,
                      58, 57]]))
        self.assertEqual(int(np.sum(e["tf"])), 2)
        # matrix: rows containing an outlier in any column go
        e = env("A = [1 2; 3 100; 4 5; 5 6; 6 7; 7 8];"
                "[x, tf] = rmoutliers(A);")
        self.assertEqual(e["x"].shape[0], 5)
        self.assertTrue(np.array_equal(
            e["tf"], [[0], [1], [0], [0], [0], [0]]))
        # column vector stays column
        x = val(f"x = rmoutliers({A}');")
        self.assertEqual(x.shape, (13, 1))

    def test_table_variables(self):
        e = env("Age = [50; 30; 50; 31; 29; 500];"
                "Score = [1; 9; 7; 8; 9; 8];"
                "T = table(Age, Score);"
                "x = filloutliers(T, 'center');")
        t = e["x"]
        self.assertEqual(t.cols[0][5, 0], 40.5)  # median of Age
        e = env("Age = [50; 30; 50; 31; 29; 500];"
                "Name = {'a'; 'b'; 'c'; 'd'; 'e'; 'f'};"
                "T = table(Age, Name);"
                "x = rmoutliers(T, 'DataVariables', 'Age');")
        self.assertEqual(e["x"].height, 5)


class TestSmoothdata(unittest.TestCase):
    def test_movmean_movmedian_window(self):
        x = val("x = smoothdata([4 8 6 -1 -2 -3 -1 3 4 5], "
                "'movmean', 3);")
        self.assertTrue(np.allclose(
            x, [[6, 6, 13 / 3, 1, -2, -2, -1 / 3, 2, 4, 4.5]]))
        x = val("x = smoothdata([1 100 2 3 4], 'movmedian', 3);")
        self.assertTrue(np.array_equal(x, [[50.5, 2, 3, 3, 3.5]]))
        e = env("[x, w] = smoothdata([1 2 3 4], 'movmean', [1 0]);")
        self.assertTrue(np.array_equal(e["x"], [[1, 1.5, 2.5, 3.5]]))
        self.assertTrue(np.array_equal(e["w"], [[1, 0]]))

    def test_dim_and_nanflag(self):
        x = val("x = smoothdata([1 2 3; 4 5 6], 2, 'movmean', 3);")
        self.assertTrue(np.array_equal(x, [[1.5, 2, 2.5],
                                           [4.5, 5, 5.5]]))
        x = val("x = smoothdata([1 NaN 3], 'movmean', 3);")
        self.assertTrue(np.array_equal(x, [[1, 2, 3]]))
        x = val("x = smoothdata([1 NaN 3], 'movmean', 3, "
                "'includenan');")
        self.assertTrue(np.all(np.isnan(x)))

    def test_gaussian_sgolay_lowess(self):
        # linear data is preserved by the regression methods
        # everywhere and by gaussian in the interior (its
        # truncated endpoint windows renormalise, as documented)
        for method in ("sgolay", "lowess", "loess",
                       "rlowess", "rloess"):
            x = val(f"x = smoothdata(2*(1:9)+1, '{method}', 5);")
            self.assertTrue(np.allclose(x, 2 * np.arange(1, 10) + 1),
                            method)
        x = val("x = smoothdata(2*(1:9)+1, 'gaussian', 5);")
        self.assertTrue(np.allclose(
            x[0, 2:-2], 2 * np.arange(3, 8) + 1))
        x = val("x = smoothdata(7*ones(1, 9), 'gaussian', 5);")
        self.assertTrue(np.allclose(x, 7.0))
        # sgolay degree 2 reproduces a quadratic exactly
        x = val("x = smoothdata((1:9).^2, 'sgolay', 5);")
        self.assertTrue(np.allclose(x, np.arange(1, 10) ** 2))
        # robust lowess shrugs off a spike that plain lowess follows
        e = env("A = ones(1, 21); A(11) = 100;"
                "x = smoothdata(A, 'rlowess', 7);"
                "y = smoothdata(A, 'lowess', 7);")
        self.assertLess(e["x"][0, 10], 2.0)
        self.assertGreater(e["y"][0, 10], 5.0)

    def test_default_window_and_sample_points(self):
        e = env("[x, w] = smoothdata(ones(1, 50));")
        self.assertTrue(np.allclose(e["x"], 1.0))
        self.assertGreaterEqual(e["w"][0, 0], 1)
        # window 3 over sample points 0,10,20: only itself inside
        x = val("x = smoothdata([1 100 3], 'movmean', 3, "
                "'SamplePoints', [0 10 20]);")
        self.assertTrue(np.array_equal(x, [[1, 100, 3]]))
        with self.assertRaises(EvalError):
            val("x = smoothdata([1 2 3], 'bogus', 3);")
        with self.assertRaises(EvalError):
            val("x = smoothdata([1 2 3], 'sgolay', 3, 'Degree', 3);")


class TestRescaleStandardize(unittest.TestCase):
    def test_documented_rescale(self):
        x = val("x = rescale(1:5);")
        self.assertTrue(np.array_equal(x, [[0, .25, .5, .75, 1]]))
        x = val("x = rescale(1:5, -1, 1);")
        self.assertTrue(np.array_equal(
            x, [[-1, -.5, 0, .5, 1]]))
        # min(A,[],1): Taraz's documented D02 deviation makes
        # plain min(A) the global extremum, not column-wise
        x = val("A = magic(3); x = rescale(A, 'InputMin', "
                "min(A, [], 1), 'InputMax', max(A, [], 1));")
        self.assertTrue(np.allclose(
            x, [[1, 0, .8], [0, .5, 1], [.2, 1, 0]]))
        x = val("x = rescale([-30 1 2 3 4 5 70], 'InputMin', 1, "
                "'InputMax', 5);")
        self.assertTrue(np.array_equal(
            x, [[0, 0, .25, .5, .75, 1, 1]]))

    def test_rescale_edges(self):
        self.assertEqual(val("x = rescale(7);")[0, 0], 0.0)
        self.assertEqual(val("x = rescale([3 3 3], 2, 9);")[0, 0],
                         2.0)
        x = val("x = rescale([1 NaN 3]);")
        self.assertTrue(math.isnan(x[0, 1]))
        self.assertTrue(np.array_equal(x[0, [0, 2]], [0, 1]))
        with self.assertRaises(EvalError):
            val("x = rescale([1 2], 5, 5);")

    def test_standardize_missing(self):
        x = val("x = standardizeMissing([2 NaN 5 3 -999 4 NaN], "
                "-999);")
        self.assertTrue(np.isnan(x[0, 4]))
        self.assertTrue(np.array_equal(
            x[0, [0, 2, 3, 5]], [2, 5, 3, 4]))
        x = val("x = standardizeMissing([1 -99 2 999 3], "
                "[-99 999]);")
        self.assertTrue(np.isnan(x[0, 1]) and np.isnan(x[0, 3]))
        # string array: sentinel becomes <missing>
        e = env('x = standardizeMissing(["a" "N/A" "b"], "N/A");'
                "y = ismissing(x);")
        self.assertTrue(np.array_equal(e["y"], [[0, 1, 0]]))


if __name__ == "__main__":
    unittest.main()
