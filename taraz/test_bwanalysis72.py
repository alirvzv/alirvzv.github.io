#!/usr/bin/env python3
"""Guard for Plan-2 step 72: binary-image analysis and
morphological reconstruction.

bwdist, bweuler, bwlabeln, bwconvhull, bwpropfilt, bwselect,
labelmatrix, imreconstruct, imhmax, imhmin, imextendedmax
and imextendedmin -- the documented MathWorks binary-analysis
and reconstruction family -- were all undefined, so a real
MATLAB script measuring distance to the nearest object,
counting objects minus holes, filtering objects by area,
selecting the object under a point, or suppressing shallow
maxima died at the first call, even though bwlabel,
bwconncomp, imerode/imdilate and imregionalmax existed.

Witnesses are hand-computed from the documented definitions:
one centre pixel in a 5x5 frame is sqrt(8) from a corner
(Euclidean), 4 city-block and 2 chessboard; a ring has Euler
number 0 (one object, one hole) and two blobs have 2; the
convex hull of the triangle (1,1),(1,3),(3,1) contains (2,2)
on its hypotenuse but not (3,3); reconstruction from a marker
inside one of two objects recovers exactly that object; a
peak of height 1 beside a peak of height 3 is suppressed by
imhmax/imextendedmax with h = 1.5 but kept with h = 0.5.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestBwdist(unittest.TestCase):
    def test_euclidean_cityblock_chessboard(self):
        e = env("BW = zeros(5); BW(3,3) = 1;"
                "D = bwdist(BW > 0);"
                "C = bwdist(BW > 0, 'cityblock');"
                "K = bwdist(BW > 0, 'chessboard');"
                "Q = bwdist(BW > 0, 'quasi-euclidean');")
        self.assertAlmostEqual(arr(e, "D")[0, 0], np.sqrt(8))
        self.assertEqual(arr(e, "D")[2, 2], 0)
        self.assertEqual(arr(e, "D")[2, 0], 2)
        self.assertEqual(arr(e, "C")[0, 0], 4)
        self.assertEqual(arr(e, "K")[0, 0], 2)
        # quasi-euclidean: 2 diagonal steps of sqrt(2)
        self.assertAlmostEqual(arr(e, "Q")[0, 0], 2 * np.sqrt(2))

    def test_nearest_index_output(self):
        e = env("BW = zeros(3,4); BW(1,4) = 1; BW(3,1) = 1;"
                "[D, IDX] = bwdist(BW > 0);")
        # linear indices are column-major: (1,4) -> 10, (3,1) -> 3
        self.assertEqual(arr(e, "IDX")[0, 3], 10)
        self.assertEqual(arr(e, "IDX")[2, 0], 3)
        self.assertEqual(arr(e, "IDX")[0, 0], 3)
        self.assertAlmostEqual(arr(e, "D")[0, 0], 2.0)


class TestEulerLabeln(unittest.TestCase):
    def test_bweuler_objects_minus_holes(self):
        e = env("R = [1 1 1; 1 0 1; 1 1 1] > 0;"
                "T = [1 0 1; 0 0 0; 0 0 0] > 0;"
                "S = ones(3) > 0;"
                "a = bweuler(R); b = bweuler(T); c = bweuler(S);"
                "d = bweuler(R, 4);")
        self.assertEqual(arr(e, "a")[0, 0], 0)   # 1 object, 1 hole
        self.assertEqual(arr(e, "b")[0, 0], 2)   # 2 objects
        self.assertEqual(arr(e, "c")[0, 0], 1)
        self.assertEqual(arr(e, "d")[0, 0], 0)

    def test_bwlabeln_2d_and_3d(self):
        e = env("BW = [1 0 0; 0 1 0; 0 0 0] > 0;"
                "[L8, n8] = bwlabeln(BW);"
                "[L4, n4] = bwlabeln(BW, 4);"
                "A = zeros(2,2,2); A(1,1,1) = 1; A(2,2,2) = 1;"
                "[L26, n26] = bwlabeln(A > 0);"
                "[L6, n6] = bwlabeln(A > 0, 6);")
        self.assertEqual(arr(e, "n8")[0, 0], 1)  # diagonal joins
        self.assertEqual(arr(e, "n4")[0, 0], 2)
        self.assertEqual(arr(e, "n26")[0, 0], 1)
        self.assertEqual(arr(e, "n6")[0, 0], 2)
        self.assertEqual(arr(e, "L6").shape, (2, 2, 2))


class TestHullFilterSelect(unittest.TestCase):
    def test_bwconvhull_triangle(self):
        e = env("BW = zeros(3); BW(1,1) = 1; BW(1,3) = 1;"
                "BW(3,1) = 1; H = bwconvhull(BW > 0, 'union');")
        want = [[1, 1, 1], [1, 1, 0], [1, 0, 0]]
        np.testing.assert_array_equal(arr(e, "H"), want)

    def test_bwpropfilt_area_range_and_largest(self):
        e = env("BW = zeros(5,7); BW(1,1) = 1;"
                "BW(3:4, 3:4) = 1; BW(1:2, 6:7) = 1;"
                "BW(5,7) = 1;"
                "F = bwpropfilt(BW > 0, 'Area', [2 4]);"
                "G = bwpropfilt(BW > 0, 'Area', 1, 'largest');"
                "S = bwpropfilt(BW > 0, 'Area', 1, 'smallest');")
        # areas are 1, 4, 4, 1 (the last touches the 2x2 block
        # only diagonally through (2,7)? no: (5,7) is isolated)
        self.assertEqual(arr(e, "F").sum(), 8)
        self.assertEqual(arr(e, "G").sum(), 4)
        self.assertEqual(arr(e, "S").sum(), 1)

    def test_bwselect_and_labelmatrix(self):
        e = env("BW = [1 1 0 1; 1 1 0 0; 0 0 0 1] > 0;"
                "S = bwselect(BW, 2, 1);"
                "CC = bwconncomp(BW); L = labelmatrix(CC);"
                "n = CC.NumObjects;")
        want = [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
        np.testing.assert_array_equal(arr(e, "S"), want)
        self.assertEqual(arr(e, "n")[0, 0], 3)
        self.assertEqual(sorted(np.unique(arr(e, "L"))),
                         [0.0, 1.0, 2.0, 3.0])
        self.assertEqual((arr(e, "L") == 1).sum(), 4)


class TestReconstruction(unittest.TestCase):
    def test_imreconstruct_binary_marker(self):
        e = env("BW = [1 1 0 1; 1 1 0 0; 0 0 0 1] > 0;"
                "M = zeros(3,4); M(2,2) = 1;"
                "R = imreconstruct(M > 0, BW);")
        want = [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
        np.testing.assert_array_equal(arr(e, "R"), want)

    def test_imreconstruct_grayscale_capped_by_mask(self):
        e = env("mask = [0 2 2 0; 0 2 3 0];"
                "marker = [0 0 0 0; 0 0 3 0];"
                "R = imreconstruct(marker, mask);")
        want = [[0, 2, 2, 0], [0, 2, 3, 0]]
        np.testing.assert_array_equal(arr(e, "R"), want)

    def test_hmax_hmin_extended(self):
        e = env("I = [0 1 0 3 0];"
                "H = imhmax(I, 1.5);"
                "E = imextendedmax(I, 1.5);"
                "E2 = imextendedmax(I, 0.5);"
                "J = [3 2 3 0 3];"
                "N = imhmin(J, 1.5);"
                "M = imextendedmin(J, 1.5);")
        # shallow peak (height 1) flattened to the saddle 0,
        # tall peak reduced by h then reconstructed to 3-1.5
        np.testing.assert_allclose(
            arr(e, "H"), [[0, 0, 0, 1.5, 0]])
        np.testing.assert_array_equal(
            arr(e, "E"), [[0, 0, 0, 1, 0]])
        np.testing.assert_array_equal(
            arr(e, "E2"), [[0, 1, 0, 1, 0]])
        # shallow valley (depth 1) raised to 3, deep valley
        # (depth 3) raised by h to 1.5
        np.testing.assert_allclose(
            arr(e, "N"), [[3, 3, 3, 1.5, 3]])
        np.testing.assert_array_equal(
            arr(e, "M"), [[0, 0, 0, 1, 0]])


class TestErrors(unittest.TestCase):
    def test_bad_method_and_property(self):
        with self.assertRaises(EvalError):
            env("D = bwdist(ones(3) > 0, 'manhattan');")
        with self.assertRaises(EvalError):
            env("F = bwpropfilt(ones(3) > 0, 'Solidity', [0 1]);")
        with self.assertRaises(EvalError):
            env("H = imhmax([0 1 0], -1);")


if __name__ == "__main__":
    unittest.main()
