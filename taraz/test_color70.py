#!/usr/bin/env python3
"""Guard for Plan-2 step 70: colour-space conversion and
thresholding.

rgb2gray, rgb2hsv, hsv2rgb, rgb2ycbcr, ycbcr2rgb, ind2rgb,
mat2gray, im2double, im2uint8, graythresh, imbinarize, immse
and psnr -- the documented MathWorks image family -- were all
undefined, so a real MATLAB script converting a colour image
to grayscale/HSV/YCbCr, thresholding it with Otsu's method or
scoring a reconstruction with PSNR died at the first call,
even though imread/imfilter/otsuthresh existed.

Witnesses are the MathWorks documented formulas and examples:
rgb2gray weights 0.2989/0.5870/0.1140, so a pure red pixel is
0.2989 and white is 0.9999; rgb2hsv([1 0 0]) = [0 1 1] and
green sits at hue 1/3; rgb2ycbcr of pure red (double) is the
studio-swing triple [(16+65.481) (128-0.168736*224) 240]/255.
Hand-computed: Otsu on a half-black/half-white image gives a
level between the modes with effectiveness 1; psnr of an
image against itself is Inf and against a constant 0.1 offset
is exactly 20 dB at peak 1; im2uint8(0.5) = 128.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestRgb2Gray(unittest.TestCase):
    def test_weights_on_image(self):
        e = env("RGB = zeros(1,3,3); RGB(1,1,1) = 1;"
                "RGB(1,2,2) = 1; RGB(1,3,3) = 1;"
                "I = rgb2gray(RGB); W = rgb2gray(ones(2,2,3));")
        np.testing.assert_allclose(
            arr(e, "I").ravel(), [0.2989, 0.5870, 0.1140],
            atol=1e-12)
        np.testing.assert_allclose(arr(e, "W"), 0.9999,
                                   atol=1e-12)

    def test_colormap_form(self):
        e = env("g = rgb2gray([1 0 0; 0 1 0]);")
        np.testing.assert_allclose(
            arr(e, "g"), [[0.2989] * 3, [0.5870] * 3],
            atol=1e-12)


class TestHsv(unittest.TestCase):
    def test_documented_primaries(self):
        e = env("h = rgb2hsv([1 0 0; 0 1 0; 0 0 1;"
                " 1 1 1; 0 0 0; 0.5 0.5 0.5]);")
        np.testing.assert_allclose(
            arr(e, "h"),
            [[0, 1, 1], [1 / 3, 1, 1], [2 / 3, 1, 1],
             [0, 0, 1], [0, 0, 0], [0, 0, 0.5]],
            atol=1e-12)

    def test_roundtrip_image(self):
        e = env("RGB = reshape(0.05:0.05:0.6, 2, 2, 3);"
                "B = hsv2rgb(rgb2hsv(RGB));")
        np.testing.assert_allclose(arr(e, "B"), arr(e, "RGB"),
                                   atol=1e-12)

    def test_hsv2rgb_known(self):
        # hue 0.5 (cyan), full saturation/value
        e = env("c = hsv2rgb([0.5 1 1; 1/6 1 1]);")
        np.testing.assert_allclose(
            arr(e, "c"), [[0, 1, 1], [1, 1, 0]], atol=1e-12)


class TestYcbcr(unittest.TestCase):
    def test_red_studio_swing(self):
        e = env("y = rgb2ycbcr([1 0 0]);")
        np.testing.assert_allclose(
            arr(e, "y").ravel(),
            [(16 + 65.481) / 255, (128 - 0.168736 * 224) / 255,
             240 / 255], atol=1e-9)

    def test_roundtrip(self):
        e = env("RGB = reshape(0.1:0.1:1.2, 2, 2, 3);"
                "B = ycbcr2rgb(rgb2ycbcr(RGB));")
        np.testing.assert_allclose(arr(e, "B"), arr(e, "RGB"),
                                   atol=1e-9)


class TestInd2RgbMat2Gray(unittest.TestCase):
    def test_ind2rgb(self):
        e = env("RGB = ind2rgb([1 2; 2 1], [1 0 0; 0 0 1]);")
        rgb = arr(e, "RGB")
        self.assertEqual(rgb.shape, (2, 2, 3))
        np.testing.assert_allclose(rgb[0, 0], [1, 0, 0])
        np.testing.assert_allclose(rgb[0, 1], [0, 0, 1])
        np.testing.assert_allclose(rgb[1, 0], [0, 0, 1])

    def test_mat2gray(self):
        e = env("g = mat2gray([0 5; 10 20]);"
                "h = mat2gray([0 5; 10 20], [0 10]);")
        np.testing.assert_allclose(
            arr(e, "g"), [[0, 0.25], [0.5, 1]], atol=1e-12)
        np.testing.assert_allclose(
            arr(e, "h"), [[0, 0.5], [1, 1]], atol=1e-12)


class TestClassConversion(unittest.TestCase):
    def test_im2double(self):
        e = env("a = im2double([0 0.5 1]);"
                "b = im2double([true false]);")
        np.testing.assert_allclose(arr(e, "a").ravel(),
                                   [0, 0.5, 1])
        np.testing.assert_allclose(arr(e, "b").ravel(), [1, 0])

    def test_im2uint8_scaling_and_clip(self):
        e = env("a = im2uint8([0 0.5 1 -0.2 1.4]);")
        np.testing.assert_allclose(
            arr(e, "a").ravel(), [0, 128, 255, 0, 255])


class TestThreshold(unittest.TestCase):
    def test_graythresh_bimodal(self):
        e = env("I = [zeros(4,4) ones(4,4)];"
                "[level, em] = graythresh(I);")
        level = float(arr(e, "level").ravel()[0])
        self.assertGreater(level, 0.0)
        self.assertLess(level, 1.0)
        self.assertAlmostEqual(
            float(arr(e, "em").ravel()[0]), 1.0, places=9)

    def test_imbinarize(self):
        e = env("I = [0 0.2; 0.8 1]; BW = imbinarize(I);"
                "BW2 = imbinarize(I, 0.5);")
        np.testing.assert_array_equal(
            np.asarray(e["BW"], dtype=bool),
            [[False, False], [True, True]])
        np.testing.assert_array_equal(
            np.asarray(e["BW2"], dtype=bool),
            [[False, False], [True, True]])

    def test_imbinarize_rgb_uses_gray(self):
        e = env("RGB = zeros(1,2,3); RGB(1,2,:) = 1;"
                "BW = imbinarize(RGB);")
        np.testing.assert_array_equal(
            np.asarray(e["BW"], dtype=bool).ravel(),
            [False, True])


class TestErrorMetrics(unittest.TestCase):
    def test_immse_psnr(self):
        e = env("A = zeros(2,2); B = 0.1*ones(2,2);"
                "m = immse(A, B); p = psnr(B, A);"
                "[pinf, snr] = psnr(A, A);")
        self.assertAlmostEqual(float(arr(e, "m").ravel()[0]),
                               0.01, places=12)
        self.assertAlmostEqual(float(arr(e, "p").ravel()[0]),
                               20.0, places=9)
        self.assertTrue(np.isinf(float(arr(e, "pinf")
                                        .ravel()[0])))

    def test_psnr_peakval(self):
        e = env("p = psnr(zeros(2), 0.1*ones(2), 255);")
        # 10*log10(255^2 / 0.01)
        self.assertAlmostEqual(
            float(arr(e, "p").ravel()[0]),
            10 * np.log10(255 ** 2 / 0.01), places=9)


class TestErrors(unittest.TestCase):
    def test_bad_shapes_raise(self):
        for src in ("rgb2gray(ones(2,2));",
                    "rgb2hsv(ones(2,4));",
                    "ind2rgb([1 2], [1 0]);",
                    "immse(ones(2), ones(3));",
                    "imbinarize(ones(2), 1.5);",
                    "mat2gray(ones(2), [1 0]);"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
