#!/usr/bin/env python3
"""Guard for Plan-2 step 50: cosine / chirp-Z / Goertzel
transforms, sample ACF/PACF/XCF, and N-D / circular convolution.

Differential probing against MathWorks' documented forms found
dct, idct, goertzel, czt, autocorr, parcorr, crosscorr, convn
and cconv all undefined, so a real MATLAB script compressing a
signal with the DCT, estimating selected DFT bins, zooming a
spectrum with the chirp Z-transform, checking a demand series
for autocorrelation before fitting ARIMA, or convolving an
array died at the first call.  Witnesses are the documented
definitions: dct is the unitary DCT-II (idct its inverse, Types
1-4), goertzel(x, i) is the DFT of x at 1-based indices i, czt
evaluates the Z-transform at z = a*w.^(-k) (defaults give the
DFT), autocorr is the Box-Jenkins sample ACF scaled by var(y,1)
so lag 0 is 1 with bounds NumSTD/sqrt(N) widened by NumMA,
parcorr fits AR models of increasing order by OLS (lag 0 is 1),
crosscorr peaks at the lag by which the first series trails the
second, convn is N-D convolution with full/same/valid, and
cconv is modulo-n circular convolution (default n = la+lb-1,
where it equals conv).  Expected numbers are hand-computed.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def val(src, name="x"):
    return run_source(src).env[name]


def env(src):
    return run_source(src).env


class TestDct(unittest.TestCase):
    def test_unitary_dct2(self):
        # dct of ones(1,4): only DC, 4 * 1/sqrt(4) = 2
        self.assertTrue(np.allclose(
            val("x = dct(ones(1, 4));"), [[2.0, 0, 0, 0]],
            atol=1e-12))
        # dct([1 0 0 0]): w(k) cos(pi (k-1)/8),
        # w = [1/2, sqrt(2)/2, sqrt(2)/2, sqrt(2)/2]
        s = math.sqrt(2) / 2
        self.assertTrue(np.allclose(
            val("x = dct([1 0 0 0]);"),
            [[0.5, s * math.cos(math.pi / 8), 0.5,
              s * math.cos(3 * math.pi / 8)]], atol=1e-12))
        # energy preserved (unitary)
        e = env("y = [1 2 3 4 5]; x = dct(y);")
        self.assertAlmostEqual(float(np.sum(e["x"] ** 2)), 55.0,
                               places=10)

    def test_idct_inverts_and_types(self):
        self.assertTrue(np.allclose(
            val("x = idct(dct([1 2 3 4]));"), [[1.0, 2, 3, 4]],
            atol=1e-12))
        for t in (1, 2, 3, 4):
            self.assertTrue(np.allclose(
                val(f"x = idct(dct([1 2 3 4], 'Type', {t}), "
                    f"'Type', {t});"),
                [[1.0, 2, 3, 4]], atol=1e-10), t)
        # Type 3 is the inverse of Type 2
        self.assertTrue(np.allclose(
            val("x = dct(dct([1 2 3 4]), 'Type', 3);"),
            [[1.0, 2, 3, 4]], atol=1e-12))

    def test_n_dim_and_matrix(self):
        # zero-pad to n=8: DC of ones(1,4) padded is 4/sqrt(8)
        e = env("x = dct(ones(1, 4), 8);")
        self.assertEqual(e["x"].shape, (1, 8))
        self.assertAlmostEqual(e["x"][0, 0], 4 / math.sqrt(8),
                               places=12)
        # truncate
        e = env("x = dct([1 2 3 4], 2);")
        self.assertEqual(e["x"].shape, (1, 2))
        # matrix: columns by default, dim=2 along rows
        e = env("A = [1 0; 0 0]; x = dct(A); y = dct(A, [], 2);")
        self.assertTrue(np.allclose(
            e["x"], [[1 / math.sqrt(2), 0], [1 / math.sqrt(2), 0]],
            atol=1e-12))
        self.assertTrue(np.allclose(
            e["y"], [[1 / math.sqrt(2), 1 / math.sqrt(2)], [0, 0]],
            atol=1e-12))
        with self.assertRaises(EvalError):
            run_source("x = dct([1 2], 'Type', 5);")


class TestGoertzelCzt(unittest.TestCase):
    def test_goertzel_bins(self):
        # DFT of [1 2 3 4] is [10, -2+2i, -2, -2-2i]
        e = env("x = goertzel([1 2 3 4], [1 2 3 4]);")
        self.assertTrue(np.allclose(
            e["x"], [[10, -2 + 2j, -2, -2 - 2j]], atol=1e-12))
        # single bin, column input gives column output
        e = env("x = goertzel([1; 2; 3; 4], 2);")
        self.assertEqual(e["x"].shape, (1, 1))
        self.assertAlmostEqual(e["x"][0, 0], -2 + 2j, places=12)
        # matrix columns, dim argument
        e = env("x = goertzel([1 0; 0 1; 0 0; 0 0], [1 2]);")
        self.assertTrue(np.allclose(
            e["x"], [[1, 1], [1, -1j]], atol=1e-12))
        with self.assertRaises(EvalError):
            run_source("x = goertzel([1 2 3], 4);")
        with self.assertRaises(EvalError):
            run_source("x = goertzel([1 2 3], 0);")

    def test_czt_defaults_to_dft(self):
        e = env("x = czt([1 2 3 4]); y = fft([1 2 3 4]);")
        self.assertTrue(np.allclose(e["x"], e["y"], atol=1e-10))
        # m=8 zero-padded DFT of [1 1]: 1 + exp(-j pi k/4)
        e = env("x = czt([1 1], 8);")
        k = np.arange(8)
        self.assertTrue(np.allclose(
            e["x"].ravel(), 1 + np.exp(-1j * math.pi * k / 4),
            atol=1e-12))

    def test_czt_zoom(self):
        # a=1, w=exp(-j pi/2): z_k = exp(j pi k/2), k=0..3 is the
        # 4-point DFT even for a longer x truncated by the sum
        e = env("x = czt([1 2 3 4], 4, exp(-1i*pi/2), 1); "
                "y = fft([1 2 3 4]);")
        self.assertTrue(np.allclose(e["x"], e["y"], atol=1e-10))
        # a=2, w=1: every point is z=2, Y = sum x(n) 2^-n
        e = env("x = czt([1 1 1], 3, 1, 2);")
        self.assertTrue(np.allclose(
            e["x"], [[1.75, 1.75, 1.75]], atol=1e-12))
        # column input, column output
        e = env("x = czt([1; 1], 4);")
        self.assertEqual(e["x"].shape, (4, 1))


class TestAutocorrParcorr(unittest.TestCase):
    def test_autocorr_values(self):
        # y = [1 2 3 4], mean 2.5, SS = 5
        # lag1: (0.75 - 0.25 + 0.75)/5 = 0.25
        # lag2: (-0.75 - 0.75)/5 = -0.3 ; lag3: -2.25/5 = -0.45
        e = env("[acf, lags, bounds] = autocorr([1 2 3 4]);")
        self.assertTrue(np.allclose(
            e["acf"].ravel(), [1, 0.25, -0.3, -0.45], atol=1e-12))
        self.assertTrue(np.array_equal(
            e["lags"].ravel(), [0.0, 1, 2, 3]))
        # bounds +/- 2/sqrt(4) = +/-1, upper first, column
        self.assertTrue(np.allclose(
            e["bounds"], [[1.0], [-1.0]], atol=1e-12))

    def test_autocorr_options(self):
        e = env("[acf, lags, bounds] = autocorr(1:100, "
                "'NumLags', 5, 'NumSTD', 1.96);")
        self.assertEqual(e["acf"].shape, (6, 1))
        self.assertAlmostEqual(e["bounds"][0, 0], 0.196, places=12)
        # positional legacy form and NumMA widening:
        # bounds = 2*sqrt((1 + 2*acf1^2)/N), acf1 = 0.25, N = 4
        e = env("[acf, lags, bounds] = autocorr([1 2 3 4], 3, 1);")
        self.assertAlmostEqual(
            e["bounds"][0, 0],
            2 * math.sqrt((1 + 2 * 0.0625) / 4), places=12)
        with self.assertRaises(EvalError):
            run_source("x = autocorr([1 2 3], 'NumLags', 3);")
        with self.assertRaises(EvalError):
            run_source("x = autocorr([1 2 3], 'Bogus', 1);")

    def test_parcorr_ols(self):
        # y_t = -y_{t-2} exactly: PACF(2) = -1, PACF(1) = 0
        e = env("[pacf, lags, bounds] = "
                "parcorr([0 1 0 -1 0 1 0 -1], 'NumLags', 3);")
        self.assertTrue(np.allclose(
            e["pacf"].ravel()[:3], [1, 0, -1], atol=1e-10))
        self.assertAlmostEqual(e["bounds"][0, 0],
                               2 / math.sqrt(8), places=12)
        # exact line: AR(1) OLS slope is 1
        e = env("pacf = parcorr([1 2 3 4 5], 'NumLags', 1);")
        self.assertTrue(np.allclose(
            e["pacf"].ravel(), [1, 1], atol=1e-10))
        # Yule-Walker option: pacf2 = (acf2 - acf1^2)/(1-acf1^2)
        # with acf = [1, 0, -3/4] gives -0.75
        e = env("pacf = parcorr([0 1 0 -1 0 1 0 -1], "
                "'NumLags', 2, 'Method', 'yw');")
        self.assertTrue(np.allclose(
            e["pacf"].ravel(), [1, 0, -0.75], atol=1e-10))


class TestCrosscorr(unittest.TestCase):
    def test_peak_at_delay(self):
        # first series trails the second by 2: peak 1 at lag +2
        e = env("[xcf, lags, bounds] = crosscorr("
                "[0 0 1 -1 0 0], [1 -1 0 0 0 0]);")
        self.assertTrue(np.array_equal(
            e["lags"].ravel(), [-5.0, -4, -3, -2, -1, 0, 1, 2, 3,
                                4, 5]))
        peak = int(np.argmax(e["xcf"]))
        self.assertEqual(e["lags"].ravel()[peak], 2.0)
        self.assertAlmostEqual(e["xcf"].ravel()[peak], 1.0,
                               places=12)
        self.assertAlmostEqual(e["bounds"][0, 0],
                               2 / math.sqrt(6), places=12)

    def test_options_and_errors(self):
        e = env("[xcf, lags] = crosscorr([1 2 3 4], [1 2 3 4], "
                "'NumLags', 1);")
        # lag 0 is 1, lag +/-1 is the lag-1 ACF 0.25
        self.assertTrue(np.allclose(
            e["xcf"].ravel(), [0.25, 1, 0.25], atol=1e-12))
        with self.assertRaises(EvalError):
            run_source("x = crosscorr([1 2 3], [1 2]);")


class TestConvnCconv(unittest.TestCase):
    def test_convn_full_same_valid(self):
        e = env("x = convn([1 2; 3 4], [1 0; 0 -1]);")
        self.assertTrue(np.array_equal(
            e["x"], [[1, 2, 0], [3, 3, -2], [0, -3, -4]]))
        # 'same' crop starts at floor(size(B)/2) per dimension,
        # the conv convention (even kernel: start 1 for size 2)
        e = env("x = convn([1 2; 3 4], [1 0; 0 -1], 'same');")
        self.assertTrue(np.array_equal(e["x"], [[3, -2], [-3, -4]]))
        e = env("x = convn([1 2 3; 4 5 6; 7 8 9], "
                "[1 0; 0 -1], 'valid');")
        # valid(i,j) = A(i+1,j+1) - A(i,j) = 4 (kernel flipped)
        self.assertTrue(np.array_equal(e["x"], [[4, 4], [4, 4]]))
        # 1-D agrees with conv; 3-D size adds
        e = env("x = convn([1 2 3], [1 1]); "
                "A = ones(2, 2, 2); B = ones(2, 1, 3); "
                "y = convn(A, B);")
        self.assertTrue(np.array_equal(e["x"], [[1.0, 3, 5, 3]]))
        self.assertEqual(e["y"].shape, (3, 2, 4))
        # peak overlap 2 (dim 1) * 1 (dim 2) * 2 (dim 3) = 4
        self.assertEqual(e["y"][1, 0, 1], 4.0)
        with self.assertRaises(EvalError):
            run_source("x = convn([1 2], [1 1], 'bogus');")

    def test_cconv(self):
        # default n = la+lb-1 equals linear convolution
        e = env("x = cconv([1 2 3], [1 1]); y = conv([1 2 3], [1 1]);")
        self.assertTrue(np.allclose(e["x"], e["y"], atol=1e-12))
        # modulo 3: linear [1 3 5 3] wraps the 3 onto the 1
        e = env("x = cconv([1 2 3], [1 1], 3);")
        self.assertTrue(np.allclose(e["x"], [[4.0, 3, 5]],
                                     atol=1e-12))
        # column inputs give a column
        e = env("x = cconv([1; 2], [1; 1], 2);")
        self.assertEqual(e["x"].shape, (2, 1))
        self.assertTrue(np.allclose(e["x"], [[3.0], [3.0]],
                                     atol=1e-12))
        with self.assertRaises(EvalError):
            run_source("x = cconv([1 2], [1 1], 0);")


if __name__ == "__main__":
    unittest.main()
