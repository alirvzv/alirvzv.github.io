#!/usr/bin/env python3
"""Guard for Plan-2 step 58: documented MATLAB window functions.

bartlett, triang, rectwin, gausswin, tukeywin, bohmanwin,
flattopwin, nuttallwin, blackmanharris, barthannwin, kaiser and
the window dispatcher were undefined, so a real MATLAB spectral
script that windows a demand or vibration signal with anything
but hamming/hann/blackman died at the first call.  Witnesses are
hand-computed from the published MathWorks equations: bartlett(5)
is [0 .5 1 .5 0] and bartlett(4) is [0 2/3 2/3 0] (zero
endpoints) while triang(5) is [1/3 2/3 1 2/3 1/3] and triang(4)
is [.4 .8 .8 .4] (nonzero endpoints); gausswin(5) endpoints are
exp(-3.125); tukeywin(9,0.5) is [0 .5 1 1 1 1 1 .5 0], r=0 is
rectangular and r=1 is Hann; bohmanwin(5) shoulders are 1/pi;
the cosine-sum windows peak at 1 in the centre with the
published endpoint residuals; kaiser endpoints are 1/I0(beta)
with I0 summed by its defining series here, independently.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def col(e, name="w"):
    return np.asarray(e[name], dtype=float).ravel()


def i0(x):
    """Modified Bessel I0 by its defining series."""
    term, total, k = 1.0, 1.0, 0
    while term > 1e-18 * total:
        k += 1
        term *= (x / 2) ** 2 / (k * k)
        total += term
    return total


class TestTriangular(unittest.TestCase):
    def test_bartlett_zero_endpoints(self):
        self.assertTrue(np.allclose(col(env("w = bartlett(5);")),
                                    [0, 0.5, 1, 0.5, 0]))
        self.assertTrue(np.allclose(col(env("w = bartlett(4);")),
                                    [0, 2 / 3, 2 / 3, 0]))
        self.assertTrue(np.allclose(col(env("w = bartlett(1);")), [1]))

    def test_triang_nonzero_endpoints(self):
        self.assertTrue(np.allclose(col(env("w = triang(5);")),
                                    [1 / 3, 2 / 3, 1, 2 / 3, 1 / 3]))
        self.assertTrue(np.allclose(col(env("w = triang(4);")),
                                    [0.4, 0.8, 0.8, 0.4]))
        self.assertTrue(np.allclose(col(env("w = triang(1);")), [1]))

    def test_rectwin_and_empty(self):
        e = env("w = rectwin(3); v = bartlett(0);")
        self.assertTrue(np.allclose(col(e), [1, 1, 1]))
        self.assertEqual(np.asarray(e["v"]).shape, (0, 1))
        self.assertEqual(np.asarray(e["w"]).shape, (3, 1))


class TestParametric(unittest.TestCase):
    def test_gausswin_default_alpha(self):
        w = col(env("w = gausswin(5);"))
        self.assertTrue(np.allclose(
            w, [math.exp(-3.125), math.exp(-0.78125), 1,
                math.exp(-0.78125), math.exp(-3.125)]))
        # alpha = 0 is rectangular; larger alpha narrows
        self.assertTrue(np.allclose(col(env("w = gausswin(5, 0);")),
                                    np.ones(5)))
        narrow = col(env("w = gausswin(9, 5);"))
        wide = col(env("w = gausswin(9, 1);"))
        self.assertLess(narrow[0], wide[0])
        self.assertAlmostEqual(narrow[4], 1.0, places=12)

    def test_tukeywin(self):
        self.assertTrue(np.allclose(
            col(env("w = tukeywin(9, 0.5);")),
            [0, 0.5, 1, 1, 1, 1, 1, 0.5, 0]))
        self.assertTrue(np.allclose(col(env("w = tukeywin(5, 0);")),
                                    np.ones(5)))
        self.assertTrue(np.allclose(col(env("w = tukeywin(5, 1);")),
                                    [0, 0.5, 1, 0.5, 0]))
        # default r = 0.5
        self.assertTrue(np.allclose(col(env("w = tukeywin(9);")),
                                    col(env("w = tukeywin(9, 0.5);"))))

    def test_kaiser(self):
        self.assertTrue(np.allclose(col(env("w = kaiser(5, 0);")),
                                    np.ones(5)))
        w = col(env("w = kaiser(9, 4);"))
        self.assertAlmostEqual(w[0], 1 / i0(4.0), places=12)
        self.assertAlmostEqual(w[4], 1.0, places=12)
        self.assertTrue(np.allclose(w, w[::-1]))
        self.assertTrue(np.all(np.diff(w[:5]) > 0))
        # default beta = 0.5
        self.assertAlmostEqual(col(env("w = kaiser(5);"))[0],
                               1 / i0(0.5), places=12)


class TestCosineSum(unittest.TestCase):
    def test_bohmanwin(self):
        self.assertTrue(np.allclose(
            col(env("w = bohmanwin(5);")),
            [0, 1 / math.pi, 1, 1 / math.pi, 0], atol=1e-12))

    def test_barthannwin(self):
        self.assertTrue(np.allclose(col(env("w = barthannwin(5);")),
                                    [0, 0.5, 1, 0.5, 0], atol=1e-12))
        w = col(env("w = barthannwin(9);"))
        # x = 1/8: 0.62 - 0.48*3/8 + 0.38*cos(-3*pi/4)
        self.assertAlmostEqual(w[1], 0.44 - 0.38 * math.sqrt(2) / 2,
                               places=12)

    def test_flattopwin(self):
        w = col(env("w = flattopwin(5);"))
        self.assertAlmostEqual(w[2], 1.0, places=6)
        self.assertAlmostEqual(w[0], -0.000421051, places=9)
        self.assertAlmostEqual(w[1], -0.05473684, places=8)
        self.assertTrue(np.allclose(w, w[::-1]))

    def test_nuttallwin(self):
        w = col(env("w = nuttallwin(5);"))
        self.assertAlmostEqual(w[2], 1.0, places=9)
        self.assertAlmostEqual(w[0], 0.0003628, places=9)
        self.assertAlmostEqual(w[1], 0.2269824, places=9)

    def test_blackmanharris(self):
        w = col(env("w = blackmanharris(5);"))
        self.assertAlmostEqual(w[2], 1.0, places=9)
        self.assertAlmostEqual(w[0], 0.00006, places=9)
        self.assertAlmostEqual(w[1], 0.21747, places=9)


class TestWindowDispatcher(unittest.TestCase):
    def test_handle_forms(self):
        self.assertTrue(np.allclose(
            col(env("w = window(@hann, 5);")), [0, 0.5, 1, 0.5, 0]))
        self.assertTrue(np.allclose(
            col(env("w = window(@bartlett, 5);")), [0, 0.5, 1, 0.5, 0]))
        self.assertTrue(np.allclose(
            col(env("w = window(@tukeywin, 9, 0.5);")),
            [0, 0.5, 1, 1, 1, 1, 1, 0.5, 0]))
        self.assertAlmostEqual(
            col(env("w = window(@kaiser, 9, 4);"))[0],
            1 / i0(4.0), places=12)
        self.assertTrue(np.allclose(
            col(env("w = window(@hamming, 5, 'periodic');")),
            col(env("w = hamming(5, 'periodic');"))))

    def test_errors(self):
        for src in ("w = bartlett(-1);", "w = bartlett(2.5);",
                    "w = tukeywin(5, 1.5);", "w = tukeywin(5, -0.1);",
                    "w = gausswin(5, -1);", "w = kaiser(5, -1);",
                    "w = window(@sin, 5);", "w = window(5);",
                    "w = rectwin('x');"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
