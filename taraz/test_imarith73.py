#!/usr/bin/env python3
"""Guard for Plan-2 step 73: image arithmetic and threshold limits.

imadd, imsubtract, immultiply, imdivide, imabsdiff, imlincomb,
imcomplement, im2bw, stretchlim and bwareafilt -- the documented
MathWorks image-arithmetic family -- were all undefined, so a
real MATLAB script adding a constant brightness offset,
subtracting a background frame, complementing a mask,
thresholding with im2bw, finding contrast-stretch limits or
keeping objects by area range died at the first call, even
though imbinarize, imadjust and bwpropfilt existed.

Witnesses are hand-computed from the documented definitions:
imadd([0.2 0.9], 0.3) = [0.5 1.2] for double (no truncation),
imdivide by zero gives 0, imcomplement of 0.25 is 0.75 and of
logical true is false, im2bw([0.4 0.6]) = [false true] at the
default level 0.5, stretchlim with zero tolerance returns
[min; max], and bwareafilt keeps exactly the objects whose
area lies in the inclusive range.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestImArith(unittest.TestCase):
    def test_add_subtract_scalar_and_image(self):
        e = env("A = [0.2 0.9; 0.1 0.4];"
                "B = imadd(A, 0.3);"
                "C = imsubtract(A, [0.2 0.4; 0.3 0.4]);"
                "D = imsubtract(1, A);")
        np.testing.assert_allclose(arr(e, "B"),
                                   [[0.5, 1.2], [0.4, 0.7]])
        np.testing.assert_allclose(arr(e, "C"),
                                   [[0.0, 0.5], [-0.2, 0.0]])
        np.testing.assert_allclose(arr(e, "D"),
                                   [[0.8, 0.1], [0.9, 0.6]])

    def test_multiply_divide_absdiff(self):
        e = env("A = [0.5 2; 3 0];"
                "M = immultiply(A, 0.5);"
                "Q = imdivide(A, [0.5 0; 2 5]);"
                "F = imabsdiff([1 2], [3 0.5]);")
        np.testing.assert_allclose(arr(e, "M"),
                                   [[0.25, 1.0], [1.5, 0.0]])
        # documented: division by zero yields 0
        np.testing.assert_allclose(arr(e, "Q"),
                                   [[1.0, 0.0], [1.5, 0.0]])
        np.testing.assert_allclose(arr(e, "F"), [[2.0, 1.5]])

    def test_logical_saturates(self):
        e = env("X = [1 0; 1 1] > 0; Y = [1 1; 0 1] > 0;"
                "S = imadd(X, Y); P = immultiply(X, Y);"
                "D = imsubtract(X, Y);")
        self.assertEqual(e["S"].dtype, bool)
        np.testing.assert_array_equal(
            e["S"], [[True, True], [True, True]])
        np.testing.assert_array_equal(
            e["P"], [[True, False], [False, True]])
        np.testing.assert_array_equal(
            e["D"], [[False, False], [True, False]])

    def test_size_mismatch_errors(self):
        with self.assertRaises(EvalError):
            env("Z = imadd(ones(2), ones(3));")

    def test_imlincomb(self):
        e = env("A = [1 2]; B = [10 20];"
                "Z = imlincomb(0.5, A, 2, B, 1);"
                "W = imlincomb(1, A, -1, B);")
        np.testing.assert_allclose(arr(e, "Z"), [[21.5, 42.0]])
        np.testing.assert_allclose(arr(e, "W"), [[-9.0, -18.0]])

    def test_imcomplement(self):
        e = env("C = imcomplement([0 0.25 1]);"
                "L = imcomplement([1 0] > 0);")
        np.testing.assert_allclose(arr(e, "C"), [[1.0, 0.75, 0.0]])
        self.assertEqual(e["L"].dtype, bool)
        np.testing.assert_array_equal(e["L"], [[False, True]])


class TestIm2bwStretchlim(unittest.TestCase):
    def test_im2bw_default_and_level(self):
        e = env("B = im2bw([0.4 0.5 0.6]);"
                "C = im2bw([0.4 0.6], 0.5);"
                "D = im2bw([0.4 0.6], 0.3);")
        self.assertEqual(e["B"].dtype, bool)
        np.testing.assert_array_equal(
            e["B"], [[False, False, True]])
        np.testing.assert_array_equal(e["C"], [[False, True]])
        np.testing.assert_array_equal(e["D"], [[True, True]])

    def test_stretchlim_zero_tol(self):
        e = env("L = stretchlim([0.2 0.5; 0.9 0.4], 0);"
                "M = stretchlim([0 1], [0 1]);")
        np.testing.assert_allclose(arr(e, "L"), [[0.2], [0.9]])
        np.testing.assert_allclose(arr(e, "M"), [[0.0], [1.0]])

    def test_stretchlim_default_saturates_tails(self):
        # 101 values 0, 0.01, ..., 1: bottom/top 1% saturated,
        # so limits sit strictly inside [0, 1].
        e = env("L = stretchlim((0:100)/100);")
        lo, hi = arr(e, "L")[:, 0]
        self.assertGreater(lo, 0.0)
        self.assertLess(lo, 0.05)
        self.assertLess(hi, 1.0)
        self.assertGreater(hi, 0.95)


class TestBwareafilt(unittest.TestCase):
    def test_range_and_count(self):
        e = env("BW = [1 0 1 1; 0 0 1 1; 0 0 0 0; 1 1 0 0] > 0;"
                "F = bwareafilt(BW, [2 3]);"
                "G = bwareafilt(BW, 1, 'largest');"
                "H = bwareafilt(BW, 1, 'smallest');")
        # objects: area1 at (1,1), area4 top-right, area2 bottom
        self.assertEqual(int(np.sum(e["F"])), 2)
        self.assertEqual(int(np.sum(e["G"])), 4)
        self.assertEqual(int(np.sum(e["H"])), 1)
        self.assertTrue(e["H"][0, 0])


if __name__ == "__main__":
    unittest.main()
