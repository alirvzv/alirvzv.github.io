#!/usr/bin/env python3
"""Guard for Plan-2 step 79: local and edge-preserving
image filters.

imgradientxy, entropyfilt, ordfilt2, integralImage,
integralBoxFilter, imguidedfilter, imbilatfilt,
imdiffusefilt, imhistmatch, adaptthresh and modefilt were
all undefined, so a real MATLAB script that took directional
gradients, local entropy or order statistics, an integral
image, guided/bilateral/diffusion smoothing, histogram
matching, an adaptive threshold or a mode filter died at
the first call, even though imgradient, imfilter, medfilt2,
stdfilt and graythresh existed.

Witnesses are hand-computed from the documented
definitions: the Sobel kernel is unnormalised, so a unit
x-ramp has Gx = 8 at the centre (Prewitt 6, central and
intermediate differences 1); entropyfilt of a 3-by-3 window
with six 0s and three 1s is H(1/3) = 0.9183 bits;
integralImage([1 2;3 4]) = [0 0 0;0 1 3;0 4 10] and its
3-by-3 box mean is 5 (sum 45 with NormalizationFactor 1);
a bilateral filter with vanishing range variance is the
identity and with huge range variance is the spatial
Gaussian; anisotropic diffusion across a unit step with
GradientThreshold 0.01 conducts nothing; adaptthresh on a
constant 0.5 image at default sensitivity 0.5 gives
1.1*0.5 = 0.55 for bright foreground and 0.9*0.5 = 0.45
for dark.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestGradientXY(unittest.TestCase):
    def test_sobel_ramp_unnormalised(self):
        e = env("I = [0 1 2; 0 1 2; 0 1 2];"
                "[gx, gy] = imgradientxy(I);"
                "[hx, hy] = imgradientxy(I', 'sobel');")
        self.assertEqual(arr(e, "gx")[1, 1], 8.0)
        self.assertTrue(np.all(arr(e, "gy") == 0))
        self.assertEqual(arr(e, "hy")[1, 1], 8.0)
        self.assertTrue(np.all(arr(e, "hx") == 0))

    def test_prewitt_central_intermediate(self):
        e = env("I = [0 1 2; 0 1 2; 0 1 2];"
                "[px, py] = imgradientxy(I, 'prewitt');"
                "[cx, cy] = imgradientxy(I, 'central');"
                "[ix, iy] = imgradientxy(I, 'intermediate');")
        self.assertEqual(arr(e, "px")[1, 1], 6.0)
        self.assertEqual(arr(e, "cx")[1, 1], 1.0)
        # replicate border: central at last column (2-1)/2
        self.assertEqual(arr(e, "cx")[1, 2], 0.5)
        self.assertEqual(arr(e, "ix")[1, 1], 1.0)
        self.assertEqual(arr(e, "ix")[1, 2], 0.0)

    def test_bad_method(self):
        with self.assertRaises(EvalError):
            env("imgradientxy(ones(3), 'roberts');")


class TestEntropyOrdMode(unittest.TestCase):
    def test_entropyfilt(self):
        e = env("J = entropyfilt([0 0 1; 0 0 1; 0 0 1],"
                " ones(3));"
                "K = entropyfilt(0.5 * ones(4));")
        h = -(2 / 3 * math.log2(2 / 3)
              + 1 / 3 * math.log2(1 / 3))
        self.assertAlmostEqual(arr(e, "J")[1, 1], h, places=12)
        self.assertTrue(np.all(arr(e, "K") == 0))

    def test_ordfilt2(self):
        e = env("A = reshape(1:9, 3, 3)';"
                "med = ordfilt2(A, 5, ones(3));"
                "mn0 = ordfilt2(A, 1, ones(3));"
                "mns = ordfilt2(A, 1, ones(3), 'symmetric');"
                "mx = ordfilt2(A, 9, ones(3), 10 * ones(3));"
                "cross = ordfilt2(A, 1,"
                " [0 1 0; 1 0 1; 0 1 0]);")
        self.assertEqual(arr(e, "med")[1, 1], 5.0)
        self.assertEqual(arr(e, "mn0")[0, 0], 0.0)
        self.assertEqual(arr(e, "mns")[0, 0], 1.0)
        self.assertEqual(arr(e, "mx")[1, 1], 19.0)
        self.assertEqual(arr(e, "cross")[1, 1], 2.0)

    def test_ordfilt2_bad_order(self):
        with self.assertRaises(EvalError):
            env("ordfilt2(ones(3), 10, ones(3));")

    def test_modefilt(self):
        e = env("J = modefilt([1 1 2; 1 2 2; 3 3 3]);"
                "K = modefilt(2 * ones(3), ones(3));"
                "L = modefilt([1 2 2; 1 2 2; 1 1 2]);")
        # counts 3/3/3: tie goes to the smallest value
        self.assertEqual(arr(e, "J")[1, 1], 1.0)
        self.assertTrue(np.all(arr(e, "K") == 2))
        self.assertEqual(arr(e, "L")[1, 1], 2.0)


class TestIntegral(unittest.TestCase):
    def test_integral_image(self):
        e = env("J = integralImage([1 2; 3 4]);")
        np.testing.assert_array_equal(
            arr(e, "J"),
            [[0, 0, 0], [0, 1, 3], [0, 4, 10]])

    def test_integral_box_filter(self):
        e = env("A = reshape(1:9, 3, 3)';"
                "B = integralBoxFilter(integralImage(A), 3);"
                "S = integralBoxFilter(integralImage(A), 3,"
                " 'NormalizationFactor', 1);"
                "R = integralBoxFilter(integralImage(A),"
                " [1 3]);"
                "D = integralBoxFilter(integralImage(A));")
        np.testing.assert_allclose(arr(e, "B"), [[5.0]])
        np.testing.assert_allclose(arr(e, "S"), [[45.0]])
        np.testing.assert_allclose(
            arr(e, "R"), [[2.0], [5.0], [8.0]])
        np.testing.assert_allclose(arr(e, "D"), [[5.0]])

    def test_integral_box_even_size(self):
        with self.assertRaises(EvalError):
            env("integralBoxFilter(integralImage(ones(4)), 2);")


class TestEdgePreserving(unittest.TestCase):
    def test_guided_constant_and_self(self):
        e = env("A = [0 0.2 0.4; 0.6 0.8 1; 1 0.8 0.6];"
                "C = imguidedfilter(0.3 * ones(5));"
                "S = imguidedfilter(A, A,"
                " 'NeighborhoodSize', [3 3],"
                " 'DegreeOfSmoothing', 1e-12);")
        self.assertTrue(np.allclose(arr(e, "C"), 0.3))
        np.testing.assert_allclose(
            arr(e, "S"), arr(e, "A"), atol=1e-6)

    def test_guided_constant_guide_is_box_mean(self):
        # guide constant => a = 0, b = local mean of A;
        # output averages b over the windows covering the
        # centre, each of which contains the impulse 9 once
        # in a 3-by-3 window, so b = 1 and the centre is 1
        e = env("A = zeros(5); A(3, 3) = 9;"
                "B = imguidedfilter(A, zeros(5),"
                " 'NeighborhoodSize', [3 3]);")
        self.assertAlmostEqual(arr(e, "B")[2, 2], 1.0,
                               places=12)

    def test_bilateral_limits(self):
        e = env("A = zeros(3); A(2, 2) = 1;"
                "C = imbilatfilt(0.4 * ones(4));"
                "I = imbilatfilt(A, 1e-12, 1);"
                "G = imbilatfilt(A, 1e12, 1);")
        self.assertTrue(np.allclose(arr(e, "C"), 0.4))
        np.testing.assert_allclose(
            arr(e, "I"), arr(e, "A"), atol=1e-9)
        s = 1 + 2 * math.exp(-0.5) + 2 * math.exp(-2.0)
        self.assertAlmostEqual(arr(e, "G")[1, 1], 1 / s ** 2,
                               places=9)

    def test_diffusion_step_and_smoothing(self):
        e = env("A = [0 0 1 1; 0 0 1 1; 0 0 1 1];"
                "B = imdiffusefilt(A,"
                " 'GradientThreshold', 0.01,"
                " 'NumberOfIterations', 5);"
                "Q = imdiffusefilt(A,"
                " 'GradientThreshold', 0.01,"
                " 'ConductionMethod', 'quadratic');"
                "R = [0 0.1 0.2 0.3; 0 0.1 0.2 0.3];"
                "S = imdiffusefilt(R,"
                " 'GradientThreshold', 10,"
                " 'NumberOfIterations', 3,"
                " 'Connectivity', 'minimal');"
                "C = imdiffusefilt(0.7 * ones(3));")
        np.testing.assert_allclose(arr(e, "B"), arr(e, "A"),
                                   atol=1e-12)
        # quadratic conduction at ratio 100 is 1/10001,
        # small but not zero like the exponential's
        np.testing.assert_allclose(arr(e, "Q"), arr(e, "A"),
                                   atol=1e-3)
        self.assertTrue(np.allclose(arr(e, "C"), 0.7))
        # flux form preserves the mean and shrinks variance
        self.assertAlmostEqual(arr(e, "S").mean(),
                               arr(e, "R").mean(), places=12)
        self.assertLess(arr(e, "S").var(), arr(e, "R").var())


class TestHistMatchAdapt(unittest.TestCase):
    def test_histmatch(self):
        e = env("I = [0 0.5; 0.5 1]; ref = [0 0; 0 1];"
                "[J, h] = imhistmatch(I, ref, 3);"
                "K = imhistmatch(I, I, 3);")
        np.testing.assert_allclose(arr(e, "h"), [[3, 0, 1]])
        np.testing.assert_allclose(arr(e, "J"),
                                   [[0, 0], [0, 1]])
        np.testing.assert_allclose(arr(e, "K"), arr(e, "I"))

    def test_adaptthresh(self):
        e = env("Tb = adaptthresh(0.5 * ones(4));"
                "Td = adaptthresh(0.5 * ones(4), 0.5,"
                " 'ForegroundPolarity', 'dark');"
                "A = zeros(3); A(2, 2) = 1;"
                "Tm = adaptthresh(A, 0.5,"
                " 'NeighborhoodSize', [3 3]);"
                "Tmed = adaptthresh(A, 0.5,"
                " 'NeighborhoodSize', [3 3],"
                " 'Statistic', 'median');"
                "Tg = adaptthresh(0.5 * ones(4), 1,"
                " 'Statistic', 'gaussian');")
        self.assertTrue(np.allclose(arr(e, "Tb"), 0.55))
        self.assertTrue(np.allclose(arr(e, "Td"), 0.45))
        self.assertAlmostEqual(arr(e, "Tm")[1, 1], 1.1 / 9,
                               places=12)
        self.assertEqual(arr(e, "Tmed")[1, 1], 0.0)
        self.assertTrue(np.allclose(arr(e, "Tg"), 0.3))

    def test_adaptthresh_bad_sensitivity(self):
        with self.assertRaises(EvalError):
            env("adaptthresh(ones(3), 2);")


if __name__ == "__main__":
    unittest.main()
