#!/usr/bin/env python3
"""Guard for Plan-2 step 90: waveform and quantization.

sinc, diric, gmonopuls, buffer, uencode, udecode,
compand and quantiz were all undefined, so a real
MATLAB script synthesising a sinc or Dirichlet pulse,
framing a signal, or running the documented
compress-quantize-expand chain died at the first call
although chirp, gauspuls, rectpuls and pulstran existed.

Witnesses are hand-computed from the documented
definitions.  sinc(x) = sin(pi x)/(pi x) with sinc(0)=1
and sinc(1)=0.  diric(x,N) = sin(Nx/2)/(N sin(x/2)) with
diric(0,N)=1, diric(pi,2)=0 and diric(2pi,2)=-1.
gmonopuls(t,fc) peaks at 1 at t = sigma = 1/(2 pi fc)
and 'cutoff' returns 2 sigma = 1/(pi fc).
buffer(1:10,4,1) frames start with the zero initial
condition; buffer(1:7,3) pads the last frame and the
two-output form returns only full frames plus remainder.
uencode with n=2 divides [-1,1] into 4 intervals, so
[-1 -0.5 0 0.5 1] encodes to [0 1 2 3 3] (saturation)
and signed to [-2 -1 0 1 1]; udecode inverts the levels
-1, -0.5, 0, 0.5 and the documented signed example
udecode(int8([-1 1 2 -5]),3) = [-0.25 0.25 0.5 -1].
compand mu-law maps V to V and round-trips through the
expander; A-law is linear A/(1+log A) near zero.
quantiz([2 9 8],[3 4 5 6 7 8 9],codebook) gives index
[0 7 6] (the documented example) and distortion is the
mean squared error.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestSincDiric(unittest.TestCase):
    def test_sinc_witness(self):
        e = env("y = sinc([0 0.5 1 -1])")
        np.testing.assert_allclose(
            arr(e, "y"),
            [[1, 2 / math.pi, 0, 0]], atol=1e-15)

    def test_sinc_matrix_shape(self):
        e = env("y = sinc([0 1; 2 0.5])")
        self.assertEqual(arr(e, "y").shape, (2, 2))
        self.assertAlmostEqual(float(arr(e, "y")[1, 1]),
                               2 / math.pi)

    def test_diric_witness(self):
        e = env("a = diric(0, 7); b = diric(pi, 2); "
                "c = diric(2*pi, 2); d = diric(pi/2, 4)")
        self.assertAlmostEqual(float(arr(e, "a")), 1.0)
        self.assertAlmostEqual(float(arr(e, "b")), 0.0,
                               places=15)
        self.assertAlmostEqual(float(arr(e, "c")), -1.0)
        # sin(4*(pi/2)/2)/(4 sin(pi/4)) = sin(pi)/(...) = 0
        self.assertAlmostEqual(float(arr(e, "d")), 0.0,
                               places=15)

    def test_diric_value(self):
        # sin(3*(pi/3)/2)/(3 sin(pi/6)) = 1/(3*0.5) = 2/3
        e = env("y = diric(pi/3, 3)")
        self.assertAlmostEqual(float(arr(e, "y")), 2 / 3,
                               places=14)

    def test_diric_bad_n_rejected(self):
        with self.assertRaises(EvalError):
            env("y = diric(1, 0)")


class TestGmonopuls(unittest.TestCase):
    def test_peak_and_cutoff(self):
        e = env("sg = 1/(2*pi*1000); "
                "y = gmonopuls([0 sg -sg], 1000); "
                "tc = gmonopuls('cutoff', 1000)")
        np.testing.assert_allclose(
            arr(e, "y"), [[0, 1, -1]], atol=1e-14)
        self.assertAlmostEqual(float(arr(e, "tc")),
                               1 / (math.pi * 1000),
                               places=15)

    def test_default_fc(self):
        e = env("y = gmonopuls(0)")
        self.assertEqual(float(arr(e, "y")), 0.0)

    def test_bad_fc_rejected(self):
        with self.assertRaises(EvalError):
            env("y = gmonopuls(0, -5)")


class TestBuffer(unittest.TestCase):
    def test_no_overlap_padded(self):
        e = env("y = buffer(1:7, 3)")
        np.testing.assert_allclose(
            arr(e, "y"),
            [[1, 4, 7], [2, 5, 0], [3, 6, 0]])

    def test_overlap_zero_initial(self):
        e = env("y = buffer(1:10, 4, 1)")
        np.testing.assert_allclose(
            arr(e, "y"),
            [[0, 3, 6, 9], [1, 4, 7, 10],
             [2, 5, 8, 0], [3, 6, 9, 0]])

    def test_overlap_nodelay_and_opt(self):
        e = env("y = buffer(1:7, 3, 1, 'nodelay'); "
                "[y2, z, op] = buffer(1:6, 3, 1)")
        np.testing.assert_allclose(
            arr(e, "y"), [[1, 3, 5], [2, 4, 6], [3, 5, 7]])
        np.testing.assert_allclose(arr(e, "op"), [[6]])

    def test_two_output_remainder(self):
        e = env("[y, z] = buffer(1:7, 3)")
        np.testing.assert_allclose(
            arr(e, "y"), [[1, 4], [2, 5], [3, 6]])
        np.testing.assert_allclose(arr(e, "z"), [[7]])

    def test_underlap(self):
        e = env("y = buffer(1:10, 2, -2)")
        np.testing.assert_allclose(
            arr(e, "y"), [[1, 5, 9], [2, 6, 10]])

    def test_bad_overlap_rejected(self):
        with self.assertRaises(EvalError):
            env("y = buffer(1:10, 3, 3)")


class TestUniformCodec(unittest.TestCase):
    def test_uencode_witness(self):
        e = env("y = uencode([-1 -0.5 0 0.5 1 2 -2], 2)")
        np.testing.assert_allclose(
            arr(e, "y"), [[0, 1, 2, 3, 3, 3, 0]])

    def test_uencode_signed_and_peak(self):
        e = env("y = uencode([-1 0 1], 2, 1, 'signed'); "
                "z = uencode([-2 0 2], 2, 2)")
        np.testing.assert_allclose(arr(e, "y"), [[-2, 0, 1]])
        np.testing.assert_allclose(arr(e, "z"), [[0, 2, 3]])

    def test_udecode_witness(self):
        e = env("x = udecode([0 1 2 3], 2); "
                "s = udecode([-1 1 2 -5], 3)")
        np.testing.assert_allclose(
            arr(e, "x"), [[-1, -0.5, 0, 0.5]])
        np.testing.assert_allclose(
            arr(e, "s"), [[-0.25, 0.25, 0.5, -1]])

    def test_udecode_wrap(self):
        e = env("x = udecode([4 9], 2, 1, 'wrap')")
        np.testing.assert_allclose(arr(e, "x"), [[-1, -0.5]])

    def test_roundtrip_levels(self):
        e = env("x = udecode(uencode([-1 -0.5 0 0.5], 2), 2)")
        np.testing.assert_allclose(
            arr(e, "x"), [[-1, -0.5, 0, 0.5]])

    def test_bad_n_rejected(self):
        with self.assertRaises(EvalError):
            env("y = uencode(0, 1)")


class TestCompandQuantiz(unittest.TestCase):
    def test_mu_endpoints_and_roundtrip(self):
        e = env("c = compand([0 1 -1], 255, 1, "
                "'mu/compressor'); "
                "x = compand(compand(0.3, 255, 1, "
                "'mu/compressor'), 255, 1, 'mu/expander')")
        np.testing.assert_allclose(
            arr(e, "c"), [[0, 1, -1]], atol=1e-14)
        self.assertAlmostEqual(float(arr(e, "x")), 0.3,
                               places=12)

    def test_mu_value(self):
        mu = 255.0
        want = math.log(1 + mu * 0.5) / math.log(1 + mu)
        e = env("y = compand(0.5, 255, 1, 'mu/compressor')")
        self.assertAlmostEqual(float(arr(e, "y")), want,
                               places=14)

    def test_a_law_linear_and_roundtrip(self):
        a = 87.6
        want = a / (1 + math.log(a)) * 0.001
        e = env("y = compand(0.001, 87.6, 1, "
                "'A/compressor'); "
                "x = compand(compand(0.7, 87.6, 1, "
                "'A/compressor'), 87.6, 1, 'A/expander'); "
                "e1 = compand(1, 87.6, 1, 'A/compressor')")
        self.assertAlmostEqual(float(arr(e, "y")), want,
                               places=14)
        self.assertAlmostEqual(float(arr(e, "x")), 0.7,
                               places=12)
        self.assertAlmostEqual(float(arr(e, "e1")), 1.0,
                               places=12)

    def test_quantiz_documented(self):
        e = env("[index, quants, distor] = quantiz("
                "[2 9 8], [3 4 5 6 7 8 9], "
                "[3 3 4 5 6 7 8 9])")
        np.testing.assert_allclose(arr(e, "index"), [[0, 7, 6]])
        np.testing.assert_allclose(arr(e, "quants"), [[3, 9, 8]])
        self.assertAlmostEqual(float(arr(e, "distor")), 1 / 3,
                               places=14)

    def test_quantiz_index_only_and_boundary(self):
        # a sample on a partition point falls in the
        # interval above it
        e = env("index = quantiz([0 1 3], [0 1 3])")
        np.testing.assert_allclose(arr(e, "index"), [[1, 2, 3]])

    def test_quantiz_bad_codebook_rejected(self):
        with self.assertRaises(EvalError):
            env("[i, q] = quantiz(1, [0 1], [1 2])")


if __name__ == "__main__":
    unittest.main()
