#!/usr/bin/env python3
"""Guard for Plan-2 step 45: classic test matrices and legacy
histogram counts.

Differential probing against MathWorks' elementary-matrices and
histogram function lists found hilb, invhilb, rosser, wilkinson,
peaks, hist and histc all undefined, so a real MATLAB script
building a Hilbert system, checking an eigensolver on the Rosser
matrix, drawing peaks, or counting with the legacy hist/histc
died at the first call.  Witnesses: hilb(3) is the documented
1/(i+j-1) matrix and invhilb(3) its exact integer inverse
[9 -36 30; -36 192 -180; 30 -180 180]; the Rosser matrix is
symmetric with the known eigenvalue cluster at 1000 (double)
and 1020; wilkinson(21) has diagonal 10,9,...,0,...,10 with
unit off-diagonals; peaks follows MathWorks' published formula.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def val(src, name="x"):
    return run_source(src).env[name]


def env(src):
    return run_source(src).env


class TestHilbert(unittest.TestCase):
    def test_hilb_documented(self):
        x = val("x = hilb(3);")
        want = np.array([[1, 1 / 2, 1 / 3],
                         [1 / 2, 1 / 3, 1 / 4],
                         [1 / 3, 1 / 4, 1 / 5]])
        self.assertTrue(np.allclose(x, want, rtol=0, atol=1e-15))

    def test_invhilb_exact_integers(self):
        x = val("x = invhilb(3);")
        want = np.array([[9, -36, 30], [-36, 192, -180],
                         [30, -180, 180]], float)
        self.assertTrue(np.array_equal(x, want))
        e = env("H = hilb(5); x = H * invhilb(5);")
        self.assertTrue(np.allclose(e["x"], np.eye(5), atol=1e-9))

    def test_sizes_and_errors(self):
        self.assertEqual(val("x = hilb(1);")[0, 0], 1.0)
        self.assertEqual(val("x = size(hilb(0));").tolist(), [[0, 0]])
        with self.assertRaises(EvalError):
            run_source("x = hilb(-1);")
        with self.assertRaises(EvalError):
            run_source("x = hilb(2.5);")


class TestRosserWilkinson(unittest.TestCase):
    def test_rosser_symmetric_eigen_cluster(self):
        e = env("A = rosser; x = max(max(abs(A - A')));"
                "d = sort(eig(A));")
        self.assertEqual(e["A"].shape, (8, 8))
        self.assertEqual(e["x"][0, 0], 0.0)
        d = np.sort(e["d"].ravel().real)
        # known Rosser spectrum: -1020.049..., 0, 0.098...,
        # 1000 (double), 1019.902..., 1020, 1020.049...
        self.assertAlmostEqual(d[0], -1020.04901843, places=5)
        self.assertAlmostEqual(d[1], 0.0, places=8)
        self.assertAlmostEqual(d[3], 1000.0, places=6)
        self.assertAlmostEqual(d[4], 1000.0, places=6)
        self.assertAlmostEqual(d[7], 1020.04901843, places=5)
        self.assertAlmostEqual(float(np.sum(d)), 4040.0, places=6)

    def test_wilkinson21(self):
        x = val("x = wilkinson(21);")
        diag = np.abs(np.arange(10, -11, -1)).astype(float)
        self.assertTrue(np.array_equal(np.diag(x), diag))
        self.assertTrue(np.array_equal(np.diag(x, 1), np.ones(20)))
        self.assertTrue(np.array_equal(np.diag(x, -1), np.ones(20)))
        # centre diagonal entry is 0, so 20 + 40 nonzeros
        self.assertEqual(np.count_nonzero(x), 60)

    def test_wilkinson_small(self):
        x = val("x = wilkinson(3);")
        self.assertTrue(np.array_equal(
            x, [[1, 1, 0], [1, 0, 1], [0, 1, 1]]))


class TestPeaks(unittest.TestCase):
    def test_peaks_formula_at_origin(self):
        # published formula at (0,0): 3*exp(-1) - (1/3)*exp(-1)
        x = val("x = peaks(0, 0);")
        self.assertAlmostEqual(x[0, 0], (3 - 1 / 3) * math.exp(-1),
                               places=12)

    def test_peaks_grid_outputs(self):
        e = env("[X, Y, Z] = peaks(5);")
        self.assertEqual(e["Z"].shape, (5, 5))
        self.assertTrue(np.allclose(e["X"][0], [-3, -1.5, 0, 1.5, 3]))
        self.assertTrue(np.allclose(e["Y"][:, 0], [-3, -1.5, 0, 1.5, 3]))
        z = val("x = peaks(5);")
        self.assertTrue(np.array_equal(z, e["Z"]))

    def test_peaks_xy_vectors(self):
        e = env("x = peaks([-3 0 3], [-3 0]);")
        self.assertEqual(e["x"].shape, (2, 3))


class TestHistHistc(unittest.TestCase):
    def test_hist_nbins(self):
        e = env("[n, c] = hist([1 2 2 3 3 3 4], 4);")
        self.assertTrue(np.array_equal(e["n"], [[1, 2, 3, 1]]))
        self.assertTrue(np.allclose(
            e["c"], [[1.375, 2.125, 2.875, 3.625]]))

    def test_hist_centers_and_matrix(self):
        e = env("[n, c] = hist([1 2 3 10], [0 2 4]);")
        # outer bins are open-ended: 10 falls in the last bin
        # edges are midpoints 1 and 3: [1 2] then [3 10]
        self.assertTrue(np.array_equal(e["n"], [[0, 2, 2]]))
        e = env("[n, c] = hist([1 10; 2 20; 3 30], 3);")
        self.assertEqual(e["n"].shape, (3, 2))
        self.assertTrue(np.array_equal(np.sum(e["n"], axis=0),
                                       [3, 3]))

    def test_histc_edges_and_bin(self):
        e = env("[n, b] = histc([1 2 2 3 4 5], [2 3 4]);")
        # bins [2,3) [3,4) and the last bin counts == 4 only
        self.assertTrue(np.array_equal(e["n"], [[2, 1, 1]]))
        self.assertTrue(np.array_equal(e["b"], [[0, 1, 1, 2, 3, 0]]))

    def test_histc_matrix_columns(self):
        e = env("n = histc([1 5; 2 6; 3 7], [1 3 5 8]);")
        self.assertTrue(np.array_equal(
            e["n"], [[2, 0], [1, 0], [0, 3], [0, 0]]))


if __name__ == "__main__":
    unittest.main()
