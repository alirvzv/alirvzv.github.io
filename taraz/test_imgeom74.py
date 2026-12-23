#!/usr/bin/env python3
"""Guard for Plan-2 step 74: image geometry, noise and local filters.

imcrop, imtranslate, imnoise, wiener2, entropy, stdfilt,
rangefilt, imboxfilt, im2gray, gray2ind, ind2gray and
label2rgb were all undefined, so a real MATLAB script cropping
a region of interest, shifting a frame, adding documented
noise, Wiener-filtering, measuring entropy or local contrast,
box-filtering, converting an indexed image or colouring a
label matrix died at the first call, even though imresize,
imrotate, imhist and medfilt2 existed.

Witnesses are hand-computed from the documented definitions:
imcrop with integer rect [xmin ymin width height] returns
height+1 by width+1 pixels (pixel centres), imtranslate by
[1 0] shifts right with zero fill, imnoise with zero variance
or zero density is the identity and salt-and-pepper at density
1 leaves only 0/1, wiener2 of a constant image is itself,
entropy of a half-black half-white image is exactly 1 bit,
rangefilt of a ramp is the window span, imboxfilt of a
constant image is itself, im2gray of pure red is 0.2989, and
gray2ind/ind2gray round-trip a black-to-white ramp.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestCropTranslate(unittest.TestCase):
    def test_imcrop_integer_rect(self):
        e = env("I = reshape(1:20, 4, 5);"
                "J = imcrop(I, [2 2 2 1]);"
                "[K, r] = imcrop(I, [1 1 0 0]);")
        # rows ymin..ymin+height, cols xmin..xmin+width
        np.testing.assert_allclose(arr(e, "J"),
                                   [[6, 10, 14], [7, 11, 15]])
        np.testing.assert_allclose(arr(e, "K"), [[1.0]])
        np.testing.assert_allclose(arr(e, "r"),
                                   [[1, 1, 0, 0]])

    def test_imcrop_clips_and_colour(self):
        e = env("I = zeros(2, 2, 3); I(:,:,1) = 1;"
                "J = imcrop(I, [2 2 5 5]);")
        self.assertEqual(arr(e, "J").shape, (1, 1, 3))
        self.assertEqual(arr(e, "J")[0, 0, 0], 1.0)

    def test_imtranslate_integer_and_fill(self):
        e = env("I = [1 2; 3 4];"
                "J = imtranslate(I, [1 0]);"
                "K = imtranslate(I, [-1 1], 'FillValues', 9);"
                "F = imtranslate(I, [1 1], 'OutputView', 'full');")
        np.testing.assert_allclose(arr(e, "J"),
                                   [[0, 1], [0, 3]])
        np.testing.assert_allclose(arr(e, "K"),
                                   [[9, 9], [2, 9]])
        np.testing.assert_allclose(arr(e, "F"),
                                   [[0, 0, 0], [0, 1, 2],
                                    [0, 3, 4]])

    def test_imtranslate_fractional_bilinear(self):
        e = env("J = imtranslate([0 1], [0.5 0]);")
        np.testing.assert_allclose(arr(e, "J"), [[0, 0.5]])


class TestNoiseWienerEntropy(unittest.TestCase):
    def test_imnoise_identity_extremes(self):
        e = env("I = [0.2 0.7; 0.5 0.9]; rng(7);"
                "A = imnoise(I, 'gaussian', 0, 0);"
                "B = imnoise(I, 'salt & pepper', 0);"
                "C = imnoise(I, 'speckle', 0);"
                "D = imnoise(I, 'salt & pepper', 1);")
        for name in "ABC":
            np.testing.assert_allclose(arr(e, name),
                                       [[0.2, 0.7], [0.5, 0.9]])
        self.assertTrue(set(np.unique(arr(e, "D")))
                        <= {0.0, 1.0})

    def test_imnoise_seeded_reproducible(self):
        e = env("I = 0.5*ones(4); rng(3);"
                "A = imnoise(I, 'gaussian', 0, 0.01); rng(3);"
                "B = imnoise(I, 'gaussian', 0, 0.01);")
        np.testing.assert_allclose(arr(e, "A"), arr(e, "B"))
        self.assertFalse(np.allclose(arr(e, "A"), 0.5))

    def test_wiener2_constant_and_noise_estimate(self):
        e = env("[J, nv] = wiener2(0.5*ones(5), [3 3]);"
                "K = wiener2([0 0 0; 0 1 0; 0 0 0], [3 3], 0);")
        np.testing.assert_allclose(arr(e, "J"), 0.5)
        self.assertAlmostEqual(float(arr(e, "nv").ravel()[0]),
                               0.0, places=12)
        # zero noise power: output equals input
        np.testing.assert_allclose(
            arr(e, "K"), [[0, 0, 0], [0, 1, 0], [0, 0, 0]])

    def test_entropy_bits(self):
        e = env("a = entropy([0 1; 0 1]);"
                "b = entropy(0.5*ones(3));"
                "c = entropy([0 1/3 2/3 1]);")
        self.assertAlmostEqual(float(arr(e, "a").ravel()[0]),
                               1.0, places=12)
        self.assertAlmostEqual(float(arr(e, "b").ravel()[0]),
                               0.0, places=12)
        self.assertAlmostEqual(float(arr(e, "c").ravel()[0]),
                               2.0, places=9)


class TestLocalFilters(unittest.TestCase):
    def test_rangefilt_and_stdfilt(self):
        e = env("I = [0 1 2; 0 1 2; 0 1 2];"
                "R = rangefilt(I); S = stdfilt(I);"
                "C = stdfilt(ones(3));")
        # centre window spans 0..2; corner window (symmetric
        # padding) spans 0..1
        self.assertEqual(arr(e, "R")[1, 1], 2.0)
        self.assertEqual(arr(e, "R")[0, 0], 1.0)
        # centre values: three each of 0,1,2 -> sample std
        # sqrt(6/8)
        self.assertAlmostEqual(arr(e, "S")[1, 1],
                               np.sqrt(6 / 8), places=12)
        np.testing.assert_allclose(arr(e, "C"), 0.0)

    def test_imboxfilt(self):
        e = env("A = imboxfilt(0.5*ones(4), 3);"
                "B = imboxfilt([0 0 0; 0 9 0; 0 0 0], 3);"
                "C = imboxfilt([1 2 3], [1 3], 'Padding', 0);")
        np.testing.assert_allclose(arr(e, "A"), 0.5)
        self.assertAlmostEqual(arr(e, "B")[1, 1], 1.0,
                               places=12)
        np.testing.assert_allclose(arr(e, "C"),
                                   [[1.0, 2.0, 5 / 3]])


class TestIndexedLabel(unittest.TestCase):
    def test_im2gray(self):
        e = env("I = zeros(1, 2, 3); I(1,1,1) = 1;"
                "I(1,2,2) = 1; G = im2gray(I);"
                "H = im2gray([0.2 0.4]);")
        np.testing.assert_allclose(arr(e, "G"),
                                   [[0.2989, 0.5870]])
        np.testing.assert_allclose(arr(e, "H"), [[0.2, 0.4]])

    def test_gray2ind_ind2gray_roundtrip(self):
        e = env("[X, map] = gray2ind([0 0.5 1], 3);"
                "G = ind2gray(X, map);"
                "R = ind2gray([1 2], [0 0 0; 1 0 0]);")
        np.testing.assert_allclose(arr(e, "X"), [[0, 1, 2]])
        np.testing.assert_allclose(
            arr(e, "map"),
            [[0, 0, 0], [0.5, 0.5, 0.5], [1, 1, 1]])
        # luminance weights sum to 0.9999, as in MATLAB
        np.testing.assert_allclose(
            arr(e, "G"), [[0, 0.5 * 0.9999, 0.9999]])
        np.testing.assert_allclose(arr(e, "R"),
                                   [[0, 0.2989]])

    def test_label2rgb(self):
        e = env("L = [0 1; 2 1];"
                "RGB = label2rgb(L, [1 0 0; 0 1 0], [0 0 1]);"
                "J = label2rgb(L, 'jet');")
        self.assertEqual(arr(e, "RGB").shape, (2, 2, 3))
        np.testing.assert_allclose(arr(e, "RGB")[0, 0],
                                   [0, 0, 1])
        np.testing.assert_allclose(arr(e, "RGB")[0, 1],
                                   [1, 0, 0])
        np.testing.assert_allclose(arr(e, "RGB")[1, 0],
                                   [0, 1, 0])
        # background defaults to black
        np.testing.assert_allclose(arr(e, "J")[0, 0],
                                   [0, 0, 0])

    def test_errors_named(self):
        with self.assertRaises(EvalError):
            env("J = imcrop(ones(3));")
        with self.assertRaises(EvalError):
            env("J = imnoise(ones(3), 'bogus');")


if __name__ == "__main__":
    unittest.main()
