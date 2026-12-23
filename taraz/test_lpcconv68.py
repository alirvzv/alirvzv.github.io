#!/usr/bin/env python3
"""Guard for Plan-2 step 68: linear-prediction conversions.

ac2poly, ac2rc, poly2rc, rc2poly, poly2ac, rc2ac, rc2lar,
lar2rc, rc2is, is2rc, poly2lsf and lsf2poly -- the documented
MathWorks linear-prediction conversion family -- were all
undefined, so a real MATLAB script moving an LPC model between
autocorrelation, prediction polynomial, reflection
coefficients, log area ratios, inverse sine parameters and
line spectral frequencies (the speech-coding parameter sets)
died at the first call, even though lpc and levinson existed.

Witnesses: the MathWorks documented examples
r = [5 -1.545 -3.9547 3.9331 1.4681 -4.75] -> ac2poly
a = [1 0.6147 0.9898 0.0004 0.0034 -0.0077], efinal = 0.1791;
k = [0.3090 0.9800 0.0031 0.0082 -0.0082] -> rc2poly
a = [1 0.6148 0.9899 0.0000 0.0032 -0.0082];
lsf = [0.7842 1.5605 1.8776 1.8984 2.3593] -> lsf2poly
a = [1 0.6148 0.9899 0.0001 0.0031 -0.0081]; and
poly2ac of that a with efinal = 0.2 gives
r = [5.5917 -1.7277 -4.4231 4.3985 1.6426 -5.3126] (column).
Hand-computed: a = [1 -0.5] has k = -0.5, and with efinal
0.75 its autocorrelation is [1; 0.5]; rc2lar(0.5) = log(1/3);
rc2is(0.5) = 1/3; poly2lsf([1 0 0]) = [pi/3; 2*pi/3].
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


def scalar(e, name):
    return float(arr(e, name).ravel()[0])


class TestAcPolyRc(unittest.TestCase):
    def test_ac2poly_documented(self):
        e = env("[a, ef] = ac2poly([5 -1.545 -3.9547 3.9331 "
                "1.4681 -4.75]);")
        np.testing.assert_allclose(
            arr(e, "a").ravel(),
            [1, 0.6147, 0.9898, 0.0004, 0.0034, -0.0077],
            atol=5e-5)
        self.assertAlmostEqual(scalar(e, "ef"), 0.1791, places=4)

    def test_rc2poly_documented(self):
        e = env("a = rc2poly([0.3090 0.9800 0.0031 0.0082 "
                "-0.0082]);")
        np.testing.assert_allclose(
            arr(e, "a").ravel(),
            [1, 0.6148, 0.9899, 0.0000, 0.0032, -0.0082],
            atol=5e-5)

    def test_poly2ac_documented(self):
        e = env("r = poly2ac([1 0.6147 0.9898 0.0004 0.0034 "
                "-0.0077], 0.2);")
        self.assertEqual(arr(e, "r").shape, (6, 1))
        np.testing.assert_allclose(
            arr(e, "r").ravel(),
            [5.5917, -1.7277, -4.4231, 4.3985, 1.6426, -5.3126],
            atol=5e-4)

    def test_first_order_exact(self):
        e = env("[k, r0] = ac2rc([1 0.5]);"
                "[a, ef] = ac2poly([1 0.5]);"
                "k2 = poly2rc([1 -0.5]);"
                "[k3, r03] = poly2rc([1 -0.5], 0.75);"
                "[a2, ef2] = rc2poly(-0.5, 1);"
                "r = poly2ac([1 -0.5], 0.75);"
                "[r2, ef3] = rc2ac(-0.5, 1);")
        self.assertAlmostEqual(scalar(e, "k"), -0.5)
        self.assertAlmostEqual(scalar(e, "r0"), 1.0)
        np.testing.assert_allclose(arr(e, "a").ravel(), [1, -0.5])
        self.assertAlmostEqual(scalar(e, "ef"), 0.75)
        self.assertAlmostEqual(scalar(e, "k2"), -0.5)
        self.assertAlmostEqual(scalar(e, "k3"), -0.5)
        self.assertAlmostEqual(scalar(e, "r03"), 1.0)
        np.testing.assert_allclose(arr(e, "a2").ravel(), [1, -0.5])
        self.assertAlmostEqual(scalar(e, "ef2"), 0.75)
        np.testing.assert_allclose(arr(e, "r").ravel(), [1, 0.5])
        np.testing.assert_allclose(arr(e, "r2").ravel(), [1, 0.5])
        self.assertAlmostEqual(scalar(e, "ef3"), 0.75)

    def test_round_trips(self):
        e = env("r = [5 -1.545 -3.9547 3.9331 1.4681 -4.75];"
                "[a, ef] = ac2poly(r);"
                "rback = poly2ac(a, ef);"
                "[k, r0] = ac2rc(r);"
                "[rback2, ef2] = rc2ac(k, r0);"
                "aback = rc2poly(poly2rc(a));"
                "kback = poly2rc(rc2poly(k));")
        r = [5, -1.545, -3.9547, 3.9331, 1.4681, -4.75]
        np.testing.assert_allclose(arr(e, "rback").ravel(), r,
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "rback2").ravel(), r,
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "aback"), arr(e, "a"),
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "kback").ravel(),
                                   arr(e, "k").ravel(), atol=1e-12)
        self.assertAlmostEqual(scalar(e, "ef2"), scalar(e, "ef"),
                               places=12)

    def test_matrix_channels(self):
        # columns are channels; a and k come back one row each
        e = env("[a, ef] = ac2poly([1 4; 0.5 2]);"
                "[k, r0] = ac2rc([1 4; 0.5 2]);")
        np.testing.assert_allclose(arr(e, "a"),
                                   [[1, -0.5], [1, -0.5]])
        np.testing.assert_allclose(arr(e, "k").ravel(), [-0.5, -0.5])
        np.testing.assert_allclose(arr(e, "r0").ravel(), [1, 4])
        np.testing.assert_allclose(arr(e, "ef").ravel(), [0.75, 3.0])

    def test_normalises_leading_coefficient(self):
        e = env("k = poly2rc([2 -1]); r = poly2ac([2 -1], 0.75);")
        self.assertAlmostEqual(scalar(e, "k"), -0.5)
        np.testing.assert_allclose(arr(e, "r").ravel(), [1, 0.5])


class TestLarIs(unittest.TestCase):
    def test_exact_values_and_inverse(self):
        e = env("lar = rc2lar(0.5); k = lar2rc(lar);"
                "isv = rc2is(0.5); k2 = is2rc(isv);"
                "larv = rc2lar([0 -0.5; 0.25 0.5]);"
                "kv = lar2rc(larv);")
        self.assertAlmostEqual(scalar(e, "lar"), np.log(1 / 3),
                               places=14)
        self.assertAlmostEqual(scalar(e, "k"), 0.5, places=14)
        self.assertAlmostEqual(scalar(e, "isv"), 1 / 3, places=14)
        self.assertAlmostEqual(scalar(e, "k2"), 0.5, places=14)
        self.assertEqual(arr(e, "larv").shape, (2, 2))
        np.testing.assert_allclose(arr(e, "kv"),
                                   [[0, -0.5], [0.25, 0.5]],
                                   atol=1e-14)


class TestLsf(unittest.TestCase):
    def test_lsf2poly_documented(self):
        e = env("a = lsf2poly([0.7842 1.5605 1.8776 1.8984 "
                "2.3593]);")
        np.testing.assert_allclose(
            arr(e, "a").ravel(),
            [1, 0.6148, 0.9899, 0.0001, 0.0031, -0.0081],
            atol=5e-5)

    def test_poly2lsf_exact_and_round_trip(self):
        e = env("lsf = poly2lsf([1 0 0]);"
                "a = lsf2poly([0.7842 1.5605 1.8776 1.8984 2.3593]);"
                "back = poly2lsf(a);"
                "a2 = lsf2poly(back);")
        np.testing.assert_allclose(
            arr(e, "lsf").ravel(), [np.pi / 3, 2 * np.pi / 3],
            atol=1e-12)
        np.testing.assert_allclose(
            arr(e, "back").ravel(),
            [0.7842, 1.5605, 1.8776, 1.8984, 2.3593], atol=1e-9)
        np.testing.assert_allclose(arr(e, "a2"), arr(e, "a"),
                                   atol=1e-12)

    def test_lsf_matrix_channels(self):
        e = env("a = lsf2poly([pi/3 pi/4; 2*pi/3 3*pi/4]);")
        # column 1 is [pi/3; 2pi/3] -> [1 0 0]
        self.assertEqual(arr(e, "a").shape, (2, 3))
        np.testing.assert_allclose(arr(e, "a")[0], [1, 0, 0],
                                   atol=1e-12)


class TestErrors(unittest.TestCase):
    def test_invalid_inputs(self):
        bad = [
            "x = ac2poly([0 0.5]);",        # r0 not positive
            "x = ac2rc([1 2]);",            # |k| >= 1
            "x = poly2rc([0 0.5]);",        # a(1) zero
            "x = rc2poly([1.5]);",          # unstable k
            "x = rc2lar(1);",
            "x = rc2is(1.5);",
            "x = lsf2poly([2 1]);",         # not increasing
            "x = lsf2poly([0 1]);",         # outside (0, pi)
            "x = poly2lsf([1 2]);",         # unstable polynomial
            "x = poly2ac([1 -0.5], -1);",   # negative efinal
        ]
        for src in bad:
            with self.assertRaises(EvalError, msg=src):
                run_source(src)


if __name__ == "__main__":
    unittest.main()
