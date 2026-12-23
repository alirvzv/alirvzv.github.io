#!/usr/bin/env python3
"""Guard for Plan-2 step 77: watershed and binary morphology.

watershed, imimposemin, bwboundaries, bwarea, bwskel,
bwdistgeodesic, bwlookup, makelut, applylut, conndef,
offsetstrel and bwfill were all undefined, so a real MATLAB
marker-controlled watershed segmentation script, a boundary
trace, a skeleton or a geodesic distance died at the first
call, even though imregionalmin, bwlabel and bwdist existed.

Witnesses are hand-computed from the documented definitions:
watershed of [0 1 2 1 0] is [1 1 0 2 2] (two minima, ridge
in the middle); bwarea weights 2-by-2 patterns 0, 1/4, 1/2,
3/4, 7/8, 1, so a single pixel has area 1, a 2-by-2 block
has area 4 and a diagonal pair has area 2.25; geodesic
distance around a wall goes the long way; makelut of
sum>=2 over 2-by-2 is the documented 0 0 0 1 0 1 1 1 ...;
offsetstrel('ball',1,2) has centre height 2 and edge
height 0; conndef(2,'minimal') is the cross.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestWatershed(unittest.TestCase):
    def test_two_basins_ridge(self):
        e = env("L = watershed([0 1 2 1 0]);")
        np.testing.assert_allclose(arr(e, "L"),
                                   [[1, 1, 0, 2, 2]])

    def test_single_minimum_no_ridge(self):
        e = env("L = watershed([2 1 0 1 2; 2 1 0 1 2]);")
        self.assertTrue(np.all(arr(e, "L") == 1))

    def test_imimposemin_only_marker_minimum(self):
        e = env("J = imimposemin([0 2 1 2 0],"
                " [1 0 0 0 0] > 0);"
                "M = imregionalmin(J);")
        self.assertTrue(np.isneginf(arr(e, "J")[0, 0]))
        np.testing.assert_allclose(
            np.asarray(e["M"], dtype=float),
            [[1, 0, 0, 0, 0]])

    def test_marker_watershed_two_objects(self):
        # two dark wells separated by a bright ridge; markers
        # in each well give exactly two basins plus ridge
        e = env("I = [0 1 3 1 0; 0 1 3 1 0];"
                "J = imimposemin(I,"
                " [1 0 0 0 1; 0 0 0 0 0] > 0);"
                "L = watershed(J);")
        lab = arr(e, "L")
        self.assertEqual(set(np.unique(lab)), {0.0, 1.0, 2.0})
        self.assertTrue(np.all(lab[:, 2] == 0))


class TestBwareaBoundaries(unittest.TestCase):
    def test_bwarea_weights(self):
        e = env("a = bwarea([0 0 0; 0 1 0; 0 0 0]);"
                "b = bwarea(ones(2));"
                "c = bwarea([1 0; 0 1]);"
                "d = bwarea(zeros(3));")
        self.assertEqual(arr(e, "a")[0, 0], 1.0)
        self.assertEqual(arr(e, "b")[0, 0], 4.0)
        self.assertEqual(arr(e, "c")[0, 0], 2.25)
        self.assertEqual(arr(e, "d")[0, 0], 0.0)

    def test_boundaries_rectangle(self):
        e = env("BW = zeros(5); BW(2:4, 2:4) = 1;"
                "[B, L, N, A] = bwboundaries(BW);"
                "n = length(B); q = size(B{1}, 1);"
                "first = B{1}(1, :);")
        self.assertEqual(arr(e, "N")[0, 0], 1)
        self.assertEqual(arr(e, "n")[0, 0], 1)
        # 3-by-3 block perimeter has 8 boundary pixels
        self.assertEqual(arr(e, "q")[0, 0], 8)
        np.testing.assert_allclose(arr(e, "first"), [[2, 2]])
        self.assertEqual(arr(e, "L").max(), 1)

    def test_boundaries_hole_and_child(self):
        # ring object with a hole, child object inside hole
        e = env("BW = zeros(9); BW(2:8, 2:8) = 1;"
                "BW(4:6, 4:6) = 0; BW(5, 5) = 1;"
                "[B, L, N, A] = bwboundaries(BW); Af = full(A);"
                "p = length(B);"
                "[B2, L2, N2] = bwboundaries(BW, 'noholes');"
                "p2 = length(B2);")
        self.assertEqual(arr(e, "N")[0, 0], 2)
        # two objects + one hole boundary
        self.assertEqual(arr(e, "p")[0, 0], 3)
        self.assertEqual(arr(e, "p2")[0, 0], 2)
        self.assertEqual(arr(e, "L").max(), 3)
        a = arr(e, "Af")
        # hole (3) enclosed by object 1; child (2) in hole
        self.assertEqual(a.shape, (3, 3))
        self.assertEqual(a[2, 0], 1)
        self.assertEqual(a[1, 2], 1)


class TestSkelGeodesic(unittest.TestCase):
    def test_bwskel_block_to_centre(self):
        e = env("S = bwskel(ones(5) > 0); n = sum(S(:));")
        self.assertEqual(arr(e, "n")[0, 0], 1)
        self.assertTrue(bool(np.asarray(e["S"])[2, 2]))

    def test_bwskel_bar_keeps_line(self):
        e = env("BW = zeros(5, 9); BW(2:4, 2:8) = 1;"
                "S = bwskel(BW > 0);")
        s = np.asarray(e["S"], dtype=bool)
        # one-pixel-wide horizontal skeleton on the mid row
        self.assertGreaterEqual(int(s[2].sum()), 4)
        self.assertFalse(s[1, :].any() or s[3, :].any())
        self.assertTrue(np.all(s[2][s[2]]))

    def test_geodesic_around_wall(self):
        # seed at (1,1); wall column 3 rows 1-4; target
        # (1,5) must travel down and around: cityblock path
        # length 4 down + 4 across + 4 up = 12
        e = env("BW = ones(5); BW(1:4, 3) = 0;"
                "D = bwdistgeodesic(BW > 0, 1, 1,"
                " 'cityblock');"
                "Q = bwdistgeodesic(BW > 0, 1, 1);")
        d = arr(e, "D")
        self.assertEqual(d[0, 0], 0)
        self.assertEqual(d[0, 4], 12)
        self.assertTrue(np.isinf(d[0, 2]))
        # quasi-euclidean diagonal steps shorten the detour
        self.assertLess(arr(e, "Q")[0, 4], 12)

    def test_geodesic_seed_image(self):
        e = env("BW = ones(3); seed = zeros(3);"
                "seed(2, 2) = 1;"
                "D = bwdistgeodesic(BW > 0, seed > 0,"
                " 'chessboard');")
        np.testing.assert_allclose(arr(e, "D"),
                                   [[1, 1, 1], [1, 0, 1],
                                    [1, 1, 1]])


class TestLutConnOffset(unittest.TestCase):
    def test_makelut_documented(self):
        e = env("lut = makelut(@(x) sum(x(:)) >= 2, 2);")
        np.testing.assert_allclose(
            arr(e, "lut").ravel(),
            [0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1])

    def test_bwlookup_majority_and_applylut(self):
        e = env("lut = makelut(@(x) sum(x(:)) >= 5, 3);"
                "BW = ones(3); BW(1, 1) = 0;"
                "A = bwlookup(BW > 0, lut);"
                "B = applylut(BW > 0, lut);")
        a = np.asarray(e["A"], dtype=bool)
        self.assertTrue(a[1, 1])
        self.assertTrue(np.array_equal(
            a, np.asarray(e["B"], dtype=bool)))

    def test_conndef(self):
        e = env("c = conndef(2, 'minimal');"
                "m = conndef(2, 'maximal');"
                "s = sum(conndef(3, 'minimal')(:));")
        np.testing.assert_allclose(arr(e, "c"),
                                   [[0, 1, 0], [1, 1, 1],
                                    [0, 1, 0]])
        self.assertTrue(np.all(arr(e, "m") == 1))
        self.assertEqual(arr(e, "s")[0, 0], 7)

    def test_offsetstrel_ball_and_dilate(self):
        e = env("SE = offsetstrel('ball', 1, 2);"
                "off = SE.Offset;"
                "I = zeros(3); I(2, 2) = 10;"
                "D = imdilate(I, SE);"
                "E = imerode(D, SE);")
        off = arr(e, "off")
        self.assertEqual(off.shape, (3, 3))
        self.assertEqual(off[1, 1], 2)
        self.assertEqual(off[0, 1], 0)
        self.assertTrue(np.isneginf(off[0, 0]))
        d = arr(e, "D")
        self.assertEqual(d[1, 1], 12)
        self.assertEqual(d[0, 1], 10)
        self.assertEqual(arr(e, "E")[1, 1], 10)

    def test_offsetstrel_matrix(self):
        e = env("SE = offsetstrel([0 1; 2 3]);"
                "o = SE.Offset(2, 2);")
        self.assertEqual(arr(e, "o")[0, 0], 3)

    def test_bwfill_holes(self):
        e = env("BW = ones(3); BW(2, 2) = 0;"
                "F = bwfill(BW > 0, 'holes');"
                "n = sum(F(:));")
        self.assertEqual(arr(e, "n")[0, 0], 9)

    def test_errors(self):
        with self.assertRaises(EvalError):
            env("L = watershed([0 1], 6);")
        with self.assertRaises(EvalError):
            env("lut = makelut(@(x) 1, 4);")
        with self.assertRaises(EvalError):
            env("D = bwdistgeodesic(ones(3) > 0, 9, 9);")


if __name__ == "__main__":
    unittest.main()
