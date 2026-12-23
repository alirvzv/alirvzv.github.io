#!/usr/bin/env python3
"""Guard for Plan-2 step 48: detrending and signal smoothing.

Differential probing against MathWorks' documented forms found
detrend, ischange, hampel, medfilt1, sgolay and sgolayfilt all
undefined, so a real MATLAB script removing a trend, finding
abrupt changes, or median/Savitzky-Golay smoothing a signal died
at the first call.  Witnesses are the documented definitions:
detrend removes the best polynomial fit (degree 0 the mean,
piecewise at breakpoints, continuous unless told otherwise),
ischange marks abrupt mean/variance/linear changes with the
segment parameters in S1/S2, hampel replaces samples more than
nsigma scaled-MAD standard deviations from the window median,
medfilt1 is the sliding median with zero padding (even order
window x(k-n/2:k+n/2-1)), and sgolay/sgolayfilt are the moving
least-squares polynomial filter whose centre row convolves the
steady state while the edge rows give the transients, so a
polynomial of the fitted order passes unchanged.  Expected
numbers are hand-computed from those definitions.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def val(src, name="x"):
    return run_source(src).env[name]


def env(src):
    return run_source(src).env


class TestDetrend(unittest.TestCase):
    def test_linear_and_mean(self):
        # exact line: nothing remains
        self.assertTrue(np.allclose(
            val("x = detrend([3 5 7 9]);"), [[0, 0, 0, 0]],
            atol=1e-12))
        # mean removal, degree 0
        self.assertTrue(np.allclose(
            val("x = detrend([1 2 4], 0);"),
            [[-4 / 3, -1 / 3, 5 / 3]]))
        # quadratic trend removed exactly
        self.assertTrue(np.allclose(
            val("t = 1:5; x = detrend(t.^2 + 2*t + 1, 2);"),
            np.zeros((1, 5)), atol=1e-10))

    def test_matrix_columnwise_and_residual_orthogonal(self):
        e = env("A = [1 10; 2 20; 4 30; 8 40]; D = detrend(A);")
        # second column is an exact line
        self.assertTrue(np.allclose(e["D"][:, 1], 0, atol=1e-12))
        # residual orthogonal to 1 and to t (least squares)
        self.assertAlmostEqual(float(e["D"][:, 0].sum()), 0.0,
                               places=10)
        self.assertAlmostEqual(
            float((e["D"][:, 0] * np.arange(1, 5)).sum()), 0.0,
            places=10)

    def test_sample_points_and_breakpoints(self):
        # trend in sample-point coordinates, not index
        self.assertTrue(np.allclose(
            val("x = detrend([0 10 20], 1, 'SamplePoints', "
                "[0 5 10]);"), np.zeros((1, 3)), atol=1e-12))
        # continuous piecewise linear: slope 1 then slope 3,
        # breakpoint at sample point 3, exact data
        self.assertTrue(np.allclose(
            val("x = detrend([0 1 2 5 8], 1, 3);"),
            np.zeros((1, 5)), atol=1e-12))
        # discontinuous segments each exact
        self.assertTrue(np.allclose(
            val("x = detrend([0 1 2 10 13 16], 1, 4, "
                "'Continuous', false);"),
            np.zeros((1, 6)), atol=1e-12))
        # logical breakpoint vector
        self.assertTrue(np.allclose(
            val("x = detrend([0 1 2 5 8], 1, "
                "[false false true false false]);"),
            np.zeros((1, 5)), atol=1e-12))

    def test_omitnan(self):
        e = env("x = detrend([1 NaN 3 4], 1, 'omitnan');")
        self.assertTrue(math.isnan(e["x"][0, 1]))
        self.assertTrue(np.allclose(
            [e["x"][0, 0], e["x"][0, 2], e["x"][0, 3]],
            [0, 0, 0], atol=1e-12))
        # includenan propagates
        e = env("x = detrend([1 NaN 3]);")
        self.assertTrue(np.isnan(e["x"]).all())


class TestIschange(unittest.TestCase):
    def test_mean_step(self):
        e = env("[tf, s1, s2] = ischange("
                "[zeros(1,10) 5*ones(1,10)]);")
        self.assertEqual(np.flatnonzero(e["tf"]).tolist(), [10])
        self.assertTrue(np.allclose(e["s1"][0, :10], 0))
        self.assertTrue(np.allclose(e["s1"][0, 10:], 5))
        self.assertTrue(np.allclose(e["s2"], 0))

    def test_max_num_changes_and_constant(self):
        e = env("tf = ischange([0 0 0 10 10 10 0 0 0], "
                "'mean', 'MaxNumChanges', 2);")
        self.assertEqual(np.flatnonzero(e["tf"]).tolist(), [3, 6])
        e = env("tf = ischange(ones(1, 20));")
        self.assertFalse(e["tf"].any())

    def test_linear_segments(self):
        # slope 1 then slope -1, continuous at the join
        e = env("A = [1:10 9:-1:1]; "
                "[tf, s1, s2] = ischange(A, 'linear', "
                "'MaxNumChanges', 1);")
        self.assertEqual(np.flatnonzero(e["tf"]).tolist(), [10])
        self.assertAlmostEqual(float(e["s1"][0, 0]), 1.0,
                               places=9)
        self.assertAlmostEqual(float(e["s1"][0, -1]), -1.0,
                               places=9)
        # segline = S1.*(1:n) + S2 reproduces the data
        seg = e["s1"] * np.arange(1, 20) + e["s2"]
        self.assertTrue(np.allclose(
            seg, [list(range(1, 11)) + list(range(9, 0, -1))],
            atol=1e-9))

    def test_variance_change(self):
        e = env("A = [repmat([1 -1], 1, 10) "
                "repmat([5 -5], 1, 10)]; "
                "[tf, s1, s2] = ischange(A, 'variance', "
                "'MaxNumChanges', 1);")
        self.assertEqual(np.flatnonzero(e["tf"]).tolist(), [20])
        # S1 mean 0, S2 variance 1 then 25 (population form)
        self.assertTrue(np.allclose(e["s1"], 0, atol=1e-9))
        self.assertAlmostEqual(float(e["s2"][0, 0]), 1.0,
                               places=9)
        self.assertAlmostEqual(float(e["s2"][0, -1]), 25.0,
                               places=9)

    def test_dim_and_errors(self):
        e = env("A = [zeros(5,1) 5*ones(5,1)]; "
                "tf = ischange(A, 'mean', 2, "
                "'MaxNumChanges', 1);")
        self.assertTrue(e["tf"][:, 1].all())
        self.assertFalse(e["tf"][:, 0].any())
        with self.assertRaises(EvalError):
            run_source("x = ischange([1 2 3], 'bogus');")
        with self.assertRaises(EvalError):
            run_source("x = ischange([1 2 3], 'Threshold', 1, "
                       "'MaxNumChanges', 1);")


class TestHampel(unittest.TestCase):
    def test_spike_replaced(self):
        e = env("[y, j, xm, xs] = hampel("
                "[1 1 1 1 100 1 1 1 1]);")
        self.assertTrue(np.array_equal(
            e["y"], [[1.0] * 9]))
        self.assertEqual(np.flatnonzero(e["j"]).tolist(), [4])
        self.assertTrue(np.allclose(e["xm"], 1))
        self.assertTrue(np.allclose(e["xs"], 0))

    def test_documented_sine_spikes(self):
        # documented example shape: spikes at 6 and 20
        e = env("x = sin(2*pi*(0:99)/100); x(6) = 2; "
                "x(20) = -2; [y, j] = hampel(x);")
        self.assertTrue(bool(e["j"][0, 5]))
        self.assertTrue(bool(e["j"][0, 19]))

    def test_k_nsigma_and_matrix(self):
        # window k=1: median of [1 10 1] is 1, MAD 0
        e = env("[y, j] = hampel([1 10 1 1 1], 1);")
        self.assertEqual(float(e["y"][0, 1]), 1.0)
        self.assertTrue(bool(e["j"][0, 1]))
        # matrix columns filtered separately
        e = env("y = hampel([1 5; 1 5; 1 50; 1 5; 1 5; "
                "1 5; 1 5]);")
        self.assertTrue(np.allclose(e["y"][:, 1], 5))
        # huge nsigma keeps everything (nonzero MAD here)
        e = env("y = hampel([1 2 100 4 5], 2, 1e9);")
        self.assertEqual(float(e["y"][0, 2]), 100.0)


class TestMedfilt1(unittest.TestCase):
    def test_default_zeropad(self):
        # windows [0 4 3] [4 3 5] [3 5 2] [5 2 8] [2 8 9]
        # [8 9 1] [9 1 0]
        self.assertTrue(np.array_equal(
            val("x = medfilt1([4 3 5 2 8 9 1]);"),
            [[3.0, 4, 3, 5, 8, 8, 1]]))

    def test_even_order_window(self):
        # y(k) median of x(k-2:k+1) for n=4, zero padded
        self.assertTrue(np.array_equal(
            val("x = medfilt1([4 3 5 2 8 9 1], 4);"),
            [[1.5, 3.5, 3.5, 4.0, 6.5, 5.0, 4.5]]))

    def test_truncate_and_nan(self):
        self.assertTrue(np.array_equal(
            val("x = medfilt1([4 3 5 2], 3, 'truncate');"),
            [[3.5, 4, 3, 3.5]]))
        e = env("x = medfilt1([1 NaN 3 4 5]);")
        self.assertTrue(np.isnan(e["x"][0, :3]).all())
        self.assertTrue(np.array_equal(
            val("x = medfilt1([1 NaN 3 4 5], 3, 'omitnan');"),
            [[0.5, 2, 3.5, 4, 4]]))

    def test_dim_and_empty_order(self):
        e = env("y = medfilt1([4 3 5; 2 8 9], [], [], 2);")
        self.assertTrue(np.array_equal(
            e["y"], [[3.0, 4, 3], [2, 8, 8]]))


class TestSgolay(unittest.TestCase):
    def test_design_matrix_known(self):
        # order 2, frame 5: centre row [-3 12 17 12 -3]/35
        e = env("[b, g] = sgolay(2, 5);")
        self.assertEqual(e["b"].shape, (5, 5))
        self.assertTrue(np.allclose(
            e["b"][2], np.array([-3, 12, 17, 12, -3]) / 35.0))
        # rows sum to 1 (constants preserved)
        self.assertTrue(np.allclose(e["b"].sum(axis=1), 1))
        # g columns are derivative filters divided by factorial:
        # smoothing, first derivative [-2 -1 0 1 2]/10, and
        # second derivative /2! = [2 -1 -2 -1 2]/14
        self.assertEqual(e["g"].shape, (5, 3))
        self.assertTrue(np.allclose(
            e["g"][:, 0], np.array([-3, 12, 17, 12, -3]) / 35.0))
        self.assertTrue(np.allclose(
            e["g"][:, 1], np.array([-2, -1, 0, 1, 2]) / 10.0))
        self.assertTrue(np.allclose(
            e["g"][:, 2], np.array([2, -1, -2, -1, 2]) / 14.0))

    def test_polynomial_passes_unchanged(self):
        e = env("t = (1:9)'; x = t.^2 - 3*t + 2; "
                "y = sgolayfilt(x, 2, 5);")
        self.assertTrue(np.allclose(e["y"], e["x"], atol=1e-10))
        e = env("t = 1:9; x = 2*t + 1; "
                "y = sgolayfilt(x, 3, 7);")
        self.assertTrue(np.allclose(e["y"], e["x"], atol=1e-10))

    def test_weights_and_dim_and_errors(self):
        e = env("t = (1:9)'; x = t.^2; "
                "y = sgolayfilt(x, 2, 5, [1 2 3 2 1]);")
        self.assertTrue(np.allclose(e["y"], e["x"], atol=1e-10))
        e = env("A = [(1:7)' (1:7)'.^2]; "
                "y = sgolayfilt(A, 2, 5, [], 1);")
        self.assertTrue(np.allclose(e["y"], e["A"], atol=1e-10))
        with self.assertRaises(EvalError):
            run_source("y = sgolayfilt([1 2 3 4 5], 5, 5);")
        with self.assertRaises(EvalError):
            run_source("y = sgolayfilt([1 2 3 4 5], 2, 4);")
        with self.assertRaises(EvalError):
            run_source("b = sgolay(2, 5, [1 1 0 1 1]);")


if __name__ == "__main__":
    unittest.main()
