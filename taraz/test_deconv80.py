#!/usr/bin/env python3
"""Guard for Plan-2 step 80: image deconvolution and
PSF/OTF conversion.

deconvlucy, deconvwnr, deconvreg, edgetaper, psf2otf and
otf2psf were all undefined, so a real MATLAB script that
deblurred an image with a known PSF (the documented
fspecial -> imfilter -> edgetaper -> deconvwnr /
deconvreg / deconvlucy workflow) died at the first call,
even though fspecial and imfilter existed.

Witnesses are hand-computed from the documented
definitions: a delta PSF has OTF identically 1 and
psf2otf/otf2psf round-trip a 3-by-3 PSF through an
8-by-8 OTF; with a delta PSF every deblurring method is
the identity; Wiener filtering with NSR = 1 on a delta
PSF halves the image (conj(H)/(|H|^2+NSR) = 1/2);
deconvreg with a scalar LRANGE uses it as the Lagrange
multiplier and a constant image is untouched because the
Laplacian of a constant is zero; Lucy-Richardson keeps a
constant image constant under a normalised PSF and
recovers a circularly blurred point better than the
blurred image itself; edgetaper leaves the centre of the
image untouched (weight 1) and a constant image
unchanged, and rejects a PSF larger than half the image.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestPsfOtf(unittest.TestCase):
    def test_delta_otf_is_one(self):
        e = env("o = psf2otf(1, [4 4]);"
                "p = otf2psf(ones(4), [1 1]);")
        self.assertTrue(np.allclose(arr(e, "o"), 1.0))
        self.assertTrue(np.allclose(arr(e, "p"), [[1.0]]))

    def test_roundtrip(self):
        e = env("psf = [0 1 0; 1 4 1; 0 1 0] / 8;"
                "o = psf2otf(psf, [8 8]);"
                "back = otf2psf(o, [3 3]);"
                "same = otf2psf(psf2otf(psf));")
        self.assertEqual(arr(e, "o").shape, (8, 8))
        self.assertTrue(np.allclose(
            arr(e, "back"), arr(e, "psf"), atol=1e-12))
        self.assertTrue(np.allclose(
            arr(e, "same"), arr(e, "psf"), atol=1e-12))

    def test_otf_dc_is_psf_sum(self):
        e = env("o = psf2otf([1 2; 3 4], [6 6]);")
        self.assertAlmostEqual(arr(e, "o")[0, 0], 10.0,
                               places=10)


class TestWienerReg(unittest.TestCase):
    def test_delta_identity_and_nsr_half(self):
        e = env("I = reshape(1:16, 4, 4)';"
                "a = deconvwnr(I, 1);"
                "b = deconvwnr(I, 1, 1);"
                "c = deconvreg(I, 1);")
        self.assertTrue(np.allclose(arr(e, "a"),
                                    arr(e, "I")))
        self.assertTrue(np.allclose(arr(e, "b"),
                                    arr(e, "I") / 2))
        self.assertTrue(np.allclose(arr(e, "c"),
                                    arr(e, "I"), atol=1e-9))

    def test_wiener_recovers_circular_blur(self):
        e = env("I = zeros(16); I(8, 8) = 1;"
                "psf = [0 1 0; 1 8 1; 0 1 0] / 12;"
                "B = imfilter(I, psf, 'conv', 'circular');"
                "J = deconvwnr(B, psf);")
        self.assertTrue(np.allclose(arr(e, "J"),
                                    arr(e, "I"), atol=1e-9))

    def test_reg_scalar_lagrange_and_constant(self):
        e = env("I = 0.5 * ones(8);"
                "psf = [0 1 0; 1 4 1; 0 1 0] / 8;"
                "[J, lag] = deconvreg(I, psf, [], 2.5);"
                "[K, lag2] = deconvreg(I, psf, 0);")
        self.assertAlmostEqual(float(arr(e, "lag")), 2.5)
        self.assertTrue(np.allclose(arr(e, "J"), 0.5,
                                    atol=1e-9))
        self.assertTrue(np.allclose(arr(e, "K"), 0.5,
                                    atol=1e-9))

    def test_reg_noisepower_residual(self):
        # With NP given, the residual power of the
        # restored image matches NP (the documented
        # constrained-least-squares condition).
        e = env("I = zeros(16); I(8, 8) = 1;"
                "psf = [0 1 0; 1 4 1; 0 1 0] / 8;"
                "B = imfilter(I, psf, 'conv', 'circular');"
                "NP = 0.001;"
                "[J, lag] = deconvreg(B, psf, NP);"
                "R = B - imfilter(J, psf, 'conv',"
                " 'circular');"
                "res = sum(R(:) .^ 2);")
        self.assertAlmostEqual(float(arr(e, "res")),
                               0.001, places=6)
        self.assertGreater(float(arr(e, "lag")), 0)


class TestLucy(unittest.TestCase):
    def test_delta_and_constant(self):
        e = env("I = reshape(1:16, 4, 4)' / 16;"
                "a = deconvlucy(I, 1);"
                "psf = [0 1 0; 1 4 1; 0 1 0] / 8;"
                "b = deconvlucy(0.5 * ones(8), psf);")
        self.assertTrue(np.allclose(arr(e, "a"),
                                    arr(e, "I"), atol=1e-12))
        self.assertTrue(np.allclose(arr(e, "b"), 0.5,
                                    atol=1e-12))

    def test_recovers_point_better_than_blur(self):
        e = env("I = zeros(16); I(8, 8) = 1;"
                "psf = [0 1 0; 1 4 1; 0 1 0] / 8;"
                "B = imfilter(I, psf, 'conv', 'circular');"
                "J = deconvlucy(B, psf, 50);"
                "eb = sum((B(:) - I(:)) .^ 2);"
                "ej = sum((J(:) - I(:)) .^ 2);")
        self.assertLess(float(arr(e, "ej")),
                        float(arr(e, "eb")) / 4)
        self.assertTrue(np.all(arr(e, "J") >= 0))

    def test_damping_suppresses(self):
        e = env("I = zeros(16); I(8, 8) = 1;"
                "psf = [0 1 0; 1 4 1; 0 1 0] / 8;"
                "B = imfilter(I, psf, 'conv', 'circular');"
                "J = deconvlucy(B, psf, 50, 100);"
                "ej = sum((J(:) - B(:)) .^ 2);")
        self.assertLess(float(arr(e, "ej")), 1e-6)


class TestEdgetaper(unittest.TestCase):
    def test_centre_and_constant_unchanged(self):
        e = env("I = reshape(1:64, 8, 8)' / 64;"
                "psf = [0 1 0; 1 4 1; 0 1 0] / 8;"
                "J = edgetaper(I, psf);"
                "K = edgetaper(0.5 * ones(8), psf);"
                "D = edgetaper(I, 1);")
        self.assertTrue(np.allclose(
            arr(e, "J")[2:6, 2:6], arr(e, "I")[2:6, 2:6]))
        self.assertTrue(np.allclose(arr(e, "K"), 0.5))
        self.assertTrue(np.allclose(arr(e, "D"),
                                    arr(e, "I")))

    def test_edge_moves_toward_blur(self):
        e = env("I = zeros(8); I(:, 1) = 1;"
                "psf = [0 1 0; 1 4 1; 0 1 0] / 8;"
                "J = edgetaper(I, psf);")
        j = arr(e, "J")
        # circular blur at (4,1) is (4 + 1 + 1)/8 = 0.75;
        # the tapered edge lies strictly between blur
        # and original.
        self.assertGreater(j[3, 0], 0.75)
        self.assertLess(j[3, 0], 1.0)

    def test_psf_too_large(self):
        with self.assertRaises(EvalError):
            env("edgetaper(ones(6), ones(5) / 25);")

    def test_bad_inputs(self):
        with self.assertRaises(EvalError):
            env("deconvwnr(ones(4), ones(5));")
        with self.assertRaises(EvalError):
            env("deconvwnr(ones(4), 1, -1);")
        with self.assertRaises(EvalError):
            env("deconvlucy(ones(4), 1, 0);")


if __name__ == "__main__":
    unittest.main()
