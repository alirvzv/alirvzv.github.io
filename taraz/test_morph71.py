#!/usr/bin/env python3
"""Guard for Plan-2 step 71: morphological image operations.

strel, getnhood, imerode, imdilate, imopen, imclose, imtophat,
imbothat, imfill, imclearborder, bwperim, bwareaopen,
imregionalmax and imregionalmin -- the documented MathWorks
morphology family -- were all undefined, so a real MATLAB
script eroding/dilating/opening a thresholded image, filling
its holes or clearing border objects died at the first call,
even though imbinarize (step 70) and bwlabel existed.

Witnesses are hand-computed from the documented definitions:
a radius-1 diamond is the 3x3 cross; dilating one pixel by it
gives that cross; eroding a 3x3 block by a 3x3 square leaves
its centre; opening removes a one-pixel spur but keeps the
block; closing fills a one-pixel hole; imfill fills the hole
of a ring; bwperim of a solid 3x3 block is its 8 border
pixels; bwareaopen removes components smaller than P.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestStrel(unittest.TestCase):
    def test_diamond_and_square_neighborhoods(self):
        e = env("SE = strel('diamond', 1);"
                "N = getnhood(SE); M = SE.Neighborhood;"
                "S = getnhood(strel('square', 3));"
                "R = getnhood(strel('rectangle', [2 3]));")
        cross = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
        np.testing.assert_array_equal(arr(e, "N"), cross)
        np.testing.assert_array_equal(arr(e, "M"), cross)
        np.testing.assert_array_equal(arr(e, "S"), np.ones((3, 3)))
        np.testing.assert_array_equal(arr(e, "R"), np.ones((2, 3)))

    def test_disk_line_pair_arbitrary(self):
        e = env("D = getnhood(strel('disk', 2));"
                "L = getnhood(strel('line', 3, 0));"
                "V = getnhood(strel('line', 3, 90));"
                "P = getnhood(strel('pair', [2 0]));"
                "A = getnhood(strel('arbitrary', [1 0; 0 1]));")
        # radius-2 disk: corners at distance sqrt(8) > 2 are out
        self.assertEqual(arr(e, "D").sum(), 13)
        self.assertEqual(arr(e, "D")[0, 0], 0)
        np.testing.assert_array_equal(arr(e, "L"), [[1, 1, 1]])
        np.testing.assert_array_equal(arr(e, "V"), [[1], [1], [1]])
        self.assertEqual(arr(e, "P").shape, (5, 1))
        self.assertEqual(arr(e, "P").sum(), 2)
        np.testing.assert_array_equal(arr(e, "A"), [[1, 0], [0, 1]])


class TestErodeDilate(unittest.TestCase):
    def test_dilate_single_pixel_cross(self):
        e = env("BW = zeros(5); BW(3,3) = 1;"
                "D = imdilate(BW > 0, strel('diamond', 1));")
        want = np.zeros((5, 5))
        want[1:4, 2] = 1
        want[2, 1:4] = 1
        np.testing.assert_array_equal(arr(e, "D"), want)

    def test_erode_block_to_centre(self):
        e = env("BW = zeros(5); BW(2:4, 2:4) = 1;"
                "E = imerode(BW > 0, strel('square', 3));")
        want = np.zeros((5, 5))
        want[2, 2] = 1
        np.testing.assert_array_equal(arr(e, "E"), want)

    def test_grayscale_min_max_and_nhood_matrix(self):
        e = env("I = [1 5 2; 4 3 6; 7 0 8];"
                "E = imerode(I, [0 1 0; 1 1 1; 0 1 0] > 0);"
                "D = imdilate(I, strel('diamond', 1));")
        # centre: cross neighbours {5,4,3,6,0} -> min 0, max 6
        self.assertEqual(arr(e, "E")[1, 1], 0)
        self.assertEqual(arr(e, "D")[1, 1], 6)
        # corner (1,1): erosion pads with +Inf, so min of
        # {1,5,4} = 1; dilation pads with -Inf, max = 5
        self.assertEqual(arr(e, "E")[0, 0], 1)
        self.assertEqual(arr(e, "D")[0, 0], 5)

    def test_open_close_tophat_bothat(self):
        e = env("BW = zeros(7); BW(2:4, 2:4) = 1; BW(3,6) = 1;"
                "O = imopen(BW > 0, strel('square', 3));"
                "BW2 = ones(5); BW2(3,3) = 0;"
                "C = imclose(BW2 > 0, strel('square', 3));"
                "T = imtophat(BW, strel('square', 3));"
                "B = imbothat(BW2, strel('square', 3));")
        want = np.zeros((7, 7))
        want[1:4, 1:4] = 1
        np.testing.assert_array_equal(arr(e, "O"), want)
        np.testing.assert_array_equal(arr(e, "C"), np.ones((5, 5)))
        # tophat keeps only the spur the opening removed
        self.assertEqual(arr(e, "T").sum(), 1)
        self.assertEqual(arr(e, "T")[2, 5], 1)
        # bothat keeps only the filled hole
        self.assertEqual(arr(e, "B").sum(), 1)
        self.assertEqual(arr(e, "B")[2, 2], 1)


class TestFillClearPerimArea(unittest.TestCase):
    def test_imfill_ring_hole(self):
        e = env("BW = zeros(5); BW(2:4, 2:4) = 1; BW(3,3) = 0;"
                "F = imfill(BW > 0, 'holes');"
                "G = imfill(BW > 0);")
        want = np.zeros((5, 5))
        want[1:4, 1:4] = 1
        np.testing.assert_array_equal(arr(e, "F"), want)
        np.testing.assert_array_equal(arr(e, "G"), want)

    def test_imfill_grayscale_hole(self):
        e = env("I = 10*ones(5); I(3,3) = 2; I(2:4,2:4) = "
                "I(2:4,2:4); I(3,3) = 2;"
                "F = imfill(I, 'holes');")
        self.assertEqual(arr(e, "F")[2, 2], 10)

    def test_imclearborder(self):
        e = env("BW = zeros(7); BW(1:2, 1:2) = 1;"
                "BW(4:5, 4:5) = 1;"
                "C = imclearborder(BW > 0);")
        want = np.zeros((7, 7))
        want[3:5, 3:5] = 1
        np.testing.assert_array_equal(arr(e, "C"), want)

    def test_bwperim_and_bwareaopen(self):
        e = env("BW = zeros(5); BW(2:4, 2:4) = 1;"
                "P = bwperim(BW > 0);"
                "BW2 = zeros(7); BW2(2,2) = 1;"
                "BW2(4:6, 4:6) = 1;"
                "A = bwareaopen(BW2 > 0, 5);")
        self.assertEqual(arr(e, "P").sum(), 8)
        self.assertEqual(arr(e, "P")[2, 2], 0)
        want = np.zeros((7, 7))
        want[3:6, 3:6] = 1
        np.testing.assert_array_equal(arr(e, "A"), want)


class TestRegional(unittest.TestCase):
    def test_regional_max_min(self):
        e = env("I = [0 0 0 0 0; 0 5 5 0 0; 0 5 5 0 1;"
                " 0 0 0 0 0];"
                "MX = imregionalmax(I);"
                "MN = imregionalmin(I);")
        mx = arr(e, "MX")
        self.assertEqual(mx.sum(), 5)
        self.assertEqual(mx[1:3, 1:3].sum(), 4)
        self.assertEqual(mx[2, 4], 1)
        mn = arr(e, "MN")
        # the zero plateau is one regional minimum
        self.assertEqual(mn[0, 0], 1)
        self.assertEqual(mn[1, 1], 0)


class TestErrors(unittest.TestCase):
    def test_bad_shape_and_args(self):
        with self.assertRaises(EvalError):
            env("SE = strel('hexagon', 2);")
        with self.assertRaises(EvalError):
            env("E = imerode(ones(3));")
        with self.assertRaises(EvalError):
            env("F = imfill(ones(3) > 0, 'bogus');")


if __name__ == "__main__":
    unittest.main()
