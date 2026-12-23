#!/usr/bin/env python3
"""Guard for Plan-2 step 75: colour-space conversion,
multilevel thresholding and quantization.

rgb2lab, lab2rgb, rgb2xyz, xyz2rgb, rgb2ntsc, ntsc2rgb,
rgb2ind, whitepoint, im2uint16, im2int16, im2single,
im2logical, multithresh and imquantize were all undefined,
so a real MATLAB script converting to CIELAB for colour
difference, to XYZ or NTSC YIQ, indexing an RGB image,
rescaling to a 16-bit class, or segmenting with multilevel
Otsu thresholds died at the first call, even though
rgb2hsv, rgb2ycbcr, graythresh and imbinarize existed.

Witnesses are hand-computed from the documented
definitions: whitepoint('d65') is [0.9504 1 1.0888],
rgb2xyz of white is that white point and of black is zero,
rgb2lab of white is [100 0 0] and of black [0 0 0],
rgb2ntsc of pure red has Y = 0.299, im2uint16(0.5) is
32768 and im2int16(1) is 32767, multithresh of three
equiprobable levels 0, 0.5, 1 sits midway between them,
and imquantize labels values at or below a level with
that level's lower class.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestXyzLab(unittest.TestCase):
    def test_whitepoint(self):
        e = env("w = whitepoint('d65');"
                "v = whitepoint;"
                "u = whitepoint('d50');")
        np.testing.assert_allclose(arr(e, "w"),
                                   [[0.9504, 1.0, 1.0888]],
                                   atol=1e-4)
        # default is the ICC (D50) white point
        np.testing.assert_allclose(arr(e, "v"), arr(e, "u"))
        np.testing.assert_allclose(arr(e, "u"),
                                   [[0.9642, 1.0, 0.8249]],
                                   atol=1e-4)

    def test_rgb2xyz_white_black_red(self):
        e = env("W = rgb2xyz([1 1 1]);"
                "K = rgb2xyz([0 0 0]);"
                "R = rgb2xyz([1 0 0]);")
        np.testing.assert_allclose(arr(e, "W"),
                                   [[0.9504, 1.0, 1.0888]],
                                   atol=2e-3)
        np.testing.assert_allclose(arr(e, "K"), [[0, 0, 0]])
        # first column of the sRGB-to-XYZ matrix
        np.testing.assert_allclose(
            arr(e, "R"), [[0.4124, 0.2126, 0.0193]],
            atol=2e-3)

    def test_xyz_round_trip_image(self):
        e = env("RGB = cat(3, [1 0.2; 0 0.5],"
                " [0 0.4; 1 0.5], [0 0.6; 0 0.5]);"
                "B = xyz2rgb(rgb2xyz(RGB));")
        np.testing.assert_allclose(arr(e, "B"),
                                   arr(e, "RGB"), atol=1e-9)

    def test_rgb2lab_white_black(self):
        e = env("W = rgb2lab([1 1 1]);"
                "K = rgb2lab([0 0 0]);")
        np.testing.assert_allclose(arr(e, "W"),
                                   [[100, 0, 0]], atol=0.05)
        np.testing.assert_allclose(arr(e, "K"),
                                   [[0, 0, 0]], atol=1e-9)

    def test_lab_round_trip_and_red(self):
        e = env("c = [0.8 0.2 0.1; 0.1 0.5 0.9];"
                "B = lab2rgb(rgb2lab(c));"
                "R = rgb2lab([1 0 0]);")
        np.testing.assert_allclose(arr(e, "B"),
                                   arr(e, "c"), atol=1e-9)
        # documented sRGB red in CIELAB D65
        np.testing.assert_allclose(
            arr(e, "R"), [[53.24, 80.09, 67.20]], atol=0.1)

    def test_lab_whitepoint_option(self):
        e = env("W = rgb2lab([1 1 1], 'WhitePoint', 'd50');"
                "B = lab2rgb(W, 'WhitePoint', 'd50');")
        np.testing.assert_allclose(arr(e, "W"),
                                   [[100, 0, 0]], atol=0.05)
        np.testing.assert_allclose(arr(e, "B"),
                                   [[1, 1, 1]], atol=1e-6)


class TestNtscInd(unittest.TestCase):
    def test_rgb2ntsc_red_and_gray(self):
        e = env("R = rgb2ntsc([1 0 0]);"
                "G = rgb2ntsc([0.5 0.5 0.5]);")
        np.testing.assert_allclose(
            arr(e, "R"), [[0.299, 0.596, 0.211]], atol=1e-9)
        # gray has no chrominance
        np.testing.assert_allclose(arr(e, "G"),
                                   [[0.5, 0, 0]], atol=1e-9)

    def test_ntsc_round_trip(self):
        e = env("c = [0.8 0.2 0.1; 0.1 0.5 0.9];"
                "B = ntsc2rgb(rgb2ntsc(c));")
        np.testing.assert_allclose(arr(e, "B"),
                                   arr(e, "c"), atol=1e-9)

    def test_rgb2ind_map(self):
        e = env("RGB = cat(3, [1 0; 0 1], zeros(2),"
                " [0 1; 1 0]);"
                "[X, map] = rgb2ind(RGB,"
                " [1 0 0; 0 0 1], 'nodither');")
        # red pixels index 0, blue pixels index 1
        np.testing.assert_allclose(arr(e, "X"),
                                   [[0, 1], [1, 0]])
        np.testing.assert_allclose(
            arr(e, "map"), [[1, 0, 0], [0, 0, 1]])

    def test_rgb2ind_n_colours(self):
        e = env("RGB = cat(3, [1 0; 0 1], zeros(2),"
                " [0 1; 1 0]);"
                "[X, map] = rgb2ind(RGB, 2, 'nodither');"
                "B = ind2rgb(X + 1, map);")
        self.assertEqual(arr(e, "map").shape[0], 2)
        np.testing.assert_allclose(arr(e, "B"),
                                   arr(e, "RGB"), atol=1e-9)


class TestClassConvert(unittest.TestCase):
    def test_im2uint16_int16(self):
        e = env("a = im2uint16([0 0.5 1]);"
                "b = im2int16([0 0.5 1]);"
                "c = im2uint16([-1 2]);")
        np.testing.assert_allclose(arr(e, "a"),
                                   [[0, 32768, 65535]])
        np.testing.assert_allclose(arr(e, "b"),
                                   [[0, 16384, 32767]])
        np.testing.assert_allclose(arr(e, "c"),
                                   [[0, 65535]])

    def test_im2single_logical(self):
        e = env("a = im2single([0 0.25 2]);"
                "b = im2logical([0 0.25; -1 0]);")
        np.testing.assert_allclose(arr(e, "a"),
                                   [[0, 0.25, 2]])
        self.assertEqual(
            np.asarray(e["b"]).tolist(),
            [[False, True], [True, False]])


class TestMultithreshQuantize(unittest.TestCase):
    def test_multithresh_three_levels(self):
        e = env("I = [zeros(4) 0.5*ones(4) ones(4)];"
                "[t, em] = multithresh(I, 2);")
        np.testing.assert_allclose(arr(e, "t"),
                                   [[0.25, 0.75]], atol=0.01)
        self.assertGreater(float(arr(e, "em")[0, 0]), 0.99)

    def test_multithresh_one_matches_graythresh(self):
        e = env("I = [zeros(4) ones(4)];"
                "t = multithresh(I);"
                "g = graythresh(I);")
        np.testing.assert_allclose(arr(e, "t"),
                                   arr(e, "g"), atol=0.01)

    def test_imquantize_labels_and_values(self):
        e = env("A = [0 0.25 0.5 0.75 1];"
                "q = imquantize(A, [0.25 0.75]);"
                "[v, idx] = imquantize(A, [0.25 0.75],"
                " [10 20 30]);")
        # at or below a level: that level's lower class
        np.testing.assert_allclose(arr(e, "q"),
                                   [[1, 1, 2, 2, 3]])
        np.testing.assert_allclose(arr(e, "v"),
                                   [[10, 10, 20, 20, 30]])
        np.testing.assert_allclose(arr(e, "idx"),
                                   [[1, 1, 2, 2, 3]])

    def test_errors(self):
        with self.assertRaises(EvalError):
            env("w = whitepoint('nope');")
        with self.assertRaises(EvalError):
            env("t = multithresh([0 1], 0);")
        with self.assertRaises(EvalError):
            env("q = imquantize([0 1], [0.5], [1 2 3]);")


if __name__ == "__main__":
    unittest.main()
