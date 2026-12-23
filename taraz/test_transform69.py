#!/usr/bin/env python3
"""Guard for Plan-2 step 69: cepstrum and Walsh/DCT transforms.

cceps, icceps, rceps, dct2, idct2, dctmtx, fwht and ifwht --
the documented MathWorks transform family -- were all
undefined, so a real MATLAB script doing cepstral echo
detection, 2-D DCT image compression or Walsh-Hadamard
spectral analysis died at the first call, even though fft,
dct and hadamard existed.

Witnesses are the MathWorks documented examples:
[xhat, delay] = cceps(1:10) gives delay 1 and
xhat = [2.2428 -0.0420 -0.0210 0.0045 0.0366 0.0788 0.1386
0.2327 0.4114 0.9249], and icceps(xhat, 2) =
[2 3 4 5 6 7 8 9 10 1]; rceps([4 1 5]) starts 1.6225 and its
minimum-phase reconstruction has the same real cepstrum;
fwht([19 -1 11 -9 -7 13 -15 5]) = [2 3 0 4 0 0 10 0] and
fwht([4 2 2 0 0 2 -2 0]) = [1 1 0 1 0 0 1 0].
Hand-computed: dctmtx(2) = [1 1; 1 -1]/sqrt(2);
dct2(ones(2)) = [2 0; 0 0]; the factorization cepstrum of
[1 -0.5] is [0 -0.5 -0.125 -1/24 ...] (root 0.5).
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestCepstrum(unittest.TestCase):
    def test_cceps_documented(self):
        e = env("[xh, nd] = cceps(1:10);")
        np.testing.assert_allclose(
            arr(e, "xh").ravel(),
            [2.2428, -0.0420, -0.0210, 0.0045, 0.0366,
             0.0788, 0.1386, 0.2327, 0.4114, 0.9249],
            atol=5e-5)
        self.assertEqual(float(arr(e, "nd").ravel()[0]), 1.0)

    def test_icceps_documented_and_roundtrip(self):
        e = env("[xh, nd] = cceps(1:10);"
                "a = icceps(xh, nd); b = icceps(xh, 2);")
        np.testing.assert_allclose(arr(e, "a").ravel(),
                                   np.arange(1, 11), atol=1e-9)
        np.testing.assert_allclose(
            arr(e, "b").ravel(),
            [2, 3, 4, 5, 6, 7, 8, 9, 10, 1], atol=1e-9)

    def test_cceps_minphase_and_padding(self):
        e = env("xh = cceps([1 -0.5 zeros(1,6)]);"
                "xp = cceps([1 -0.5], 8);")
        # root 0.5: cepstrum -0.5^k/k for k >= 1, aliased tail
        self.assertAlmostEqual(arr(e, "xh").ravel()[1], -0.5,
                               places=3)
        self.assertEqual(arr(e, "xp").size, 8)
        np.testing.assert_allclose(arr(e, "xp"), arr(e, "xh"),
                                   atol=1e-12)

    def test_cceps_factorization_output(self):
        e = env("[xh, nd, xh1] = cceps([1 -0.5 0 0]);")
        np.testing.assert_allclose(
            arr(e, "xh1").ravel(),
            [0, -0.5, -0.125, -1.0 / 24.0], atol=1e-12)

    def test_rceps_documented(self):
        e = env("[y, ym] = rceps([4 1 5]); y2 = rceps(ym);")
        self.assertAlmostEqual(arr(e, "y").ravel()[0], 1.6225,
                               places=4)
        np.testing.assert_allclose(arr(e, "y2"), arr(e, "y"),
                                   atol=1e-10)
        # minimum phase: ym(1) is the largest magnitude root
        # product, all roots of ym inside the unit circle
        roots = np.roots(arr(e, "ym").ravel())
        self.assertTrue(np.all(np.abs(roots) < 1.0))

    def test_rceps_matrix_columns(self):
        e = env("y = rceps([4 1; 1 2; 5 3]);"
                "yc = rceps([4; 1; 5]);")
        self.assertEqual(arr(e, "y").shape, (3, 2))
        np.testing.assert_allclose(arr(e, "y")[:, 0],
                                   arr(e, "yc").ravel(),
                                   atol=1e-12)

    def test_cepstrum_errors(self):
        with self.assertRaises(EvalError):
            env("cceps([1+1i 2]);")
        with self.assertRaises(EvalError):
            env("rceps([]);")


class TestDct2(unittest.TestCase):
    def test_dctmtx(self):
        e = env("D = dctmtx(2); D4 = dctmtx(4);")
        np.testing.assert_allclose(
            arr(e, "D"),
            np.array([[1, 1], [1, -1]]) / np.sqrt(2),
            atol=1e-12)
        d4 = arr(e, "D4")
        np.testing.assert_allclose(d4 @ d4.T, np.eye(4),
                                   atol=1e-12)
        np.testing.assert_allclose(
            d4[0], np.full(4, 0.5), atol=1e-12)

    def test_dct2_hand_and_roundtrip(self):
        e = env("B = dct2(ones(2));"
                "A = [1 2 3; 4 5 6]; C = dct2(A);"
                "R = idct2(C); D = dctmtx(2);"
                "M = D * A * dctmtx(3)';")
        np.testing.assert_allclose(arr(e, "B"),
                                   [[2, 0], [0, 0]], atol=1e-12)
        np.testing.assert_allclose(arr(e, "C"), arr(e, "M"),
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "R"), arr(e, "A"),
                                   atol=1e-12)

    def test_dct2_pad_truncate(self):
        e = env("B = dct2([1 2; 3 4], 4, 4);"
                "R = idct2(B);")
        self.assertEqual(arr(e, "B").shape, (4, 4))
        np.testing.assert_allclose(arr(e, "R")[:2, :2],
                                   [[1, 2], [3, 4]], atol=1e-12)
        np.testing.assert_allclose(arr(e, "R")[2:, :], 0,
                                   atol=1e-12)


class TestFwht(unittest.TestCase):
    def test_fwht_documented(self):
        e = env("y = fwht([19 -1 11 -9 -7 13 -15 5]);"
                "z = fwht([4 2 2 0 0 2 -2 0]);"
                "x = ifwht(z);")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [2, 3, 0, 4, 0, 0, 10, 0],
            atol=1e-12)
        np.testing.assert_allclose(
            arr(e, "z").ravel(), [1, 1, 0, 1, 0, 0, 1, 0],
            atol=1e-12)
        np.testing.assert_allclose(
            arr(e, "x").ravel(), [4, 2, 2, 0, 0, 2, -2, 0],
            atol=1e-12)

    def test_fwht_orderings(self):
        # sequency coefficients [2 3 0 4 0 0 10 0]; dyadic
        # order lists sequency 0,1,3,2,6,7,5,4 and hadamard
        # order lists sequency 0,4,6,2,3,7,5,1 (MathWorks).
        e = env("x = [19 -1 11 -9 -7 13 -15 5];"
                "yd = fwht(x, [], 'dyadic');"
                "yh = fwht(x, [], 'hadamard');"
                "xd = ifwht(yd, [], 'dyadic');"
                "xh = ifwht(yh, [], 'hadamard');")
        np.testing.assert_allclose(
            arr(e, "yd").ravel(), [2, 3, 4, 0, 10, 0, 0, 0],
            atol=1e-12)
        np.testing.assert_allclose(
            arr(e, "yh").ravel(), [2, 0, 10, 0, 4, 0, 0, 3],
            atol=1e-12)
        np.testing.assert_allclose(arr(e, "xd").ravel(),
                                   arr(e, "x").ravel(),
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "xh").ravel(),
                                   arr(e, "x").ravel(),
                                   atol=1e-12)

    def test_fwht_padding_and_matrix(self):
        e = env("y = fwht([1 2 3]);"
                "Y = fwht([1 0; 0 1; 0 0; 0 0]);"
                "yt = fwht([1 2 3 4 5], 4);")
        self.assertEqual(arr(e, "y").size, 4)
        np.testing.assert_allclose(arr(e, "y").ravel(),
                                   [1.5, 0, -1, 0.5], atol=1e-12)
        np.testing.assert_allclose(
            arr(e, "Y"),
            [[0.25, 0.25], [0.25, 0.25],
             [0.25, -0.25], [0.25, -0.25]], atol=1e-12)
        self.assertEqual(arr(e, "yt").size, 4)

    def test_fwht_errors(self):
        with self.assertRaises(EvalError):
            env("fwht([1 2], 3);")
        with self.assertRaises(EvalError):
            env("fwht([1 2], [], 'bogus');")


if __name__ == "__main__":
    unittest.main()
