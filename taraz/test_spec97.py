#!/usr/bin/env python3
"""Guard for Plan-2 step 97: special functions.

besselj, bessely, besseli, besselk, besselh, airy, legendre,
betainc, gammainc and erfcx were all undefined, so a documented
MathWorks special-functions script died at the first call even
though gamma, beta, erf and psi already existed.

Witnesses are hand-known values and identities, not the
implementation: J0(1) = 0.7651976865579666, Y0(1) =
0.088256964215677, I0(1) = 1.2660658777520084, K0(1) =
0.42102443824070834, H0^(1)(1) = J0(1) + i*Y0(1), the Bessel
recurrence J0(z) + J2(z) = 2*J1(z)/z, scaled besseli(0,1000,1)
finite near 1/sqrt(2*pi*1000) where the unscaled value
overflows, besselj(0,1i,1) = exp(-1)*I0(1); Ai(0) =
0.3550280538878172, Ai'(0) = -0.2588194037928068, Bi(0) =
0.6149266274460007, Bi'(0) = 0.4482883573538264 and the Airy
Wronskian Ai*Bi' - Ai'*Bi = 1/pi; the documented legendre
example legendre(2,0:0.1:0.2) = [-0.5 -0.485 -0.44;
0 -0.2985 -0.5879; 3 2.97 2.88] with 'sch'/'norm' scalings;
betainc(0.5,2,3) = 0.6875 exactly (polynomial integral);
gammainc(1,1) = 1-exp(-1), its 'upper' exp(-1) and its
'scaledlower' exp(1)-1; erfcx(0) = 1 and erfcx(1) =
0.427583576155807.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


def carr(e, name):
    return np.asarray(e[name], dtype=complex)


class TestBessel(unittest.TestCase):
    def test_known_values_at_one(self):
        e = env("j = besselj(0, 1); y = bessely(0, 1); "
                "i = besseli(0, 1); k = besselk(0, 1); "
                "h1 = besselh(0, 1, 1); h2 = besselh(0, 2, 1)")
        self.assertAlmostEqual(arr(e, "j").item(),
                               0.7651976865579666, places=14)
        self.assertAlmostEqual(arr(e, "y").item(),
                               0.088256964215677, places=13)
        self.assertAlmostEqual(arr(e, "i").item(),
                               1.2660658777520084, places=14)
        self.assertAlmostEqual(arr(e, "k").item(),
                               0.42102443824070834, places=14)
        self.assertAlmostEqual(carr(e, "h1").item(),
                               0.7651976865579666
                               + 0.088256964215677j, places=13)
        self.assertAlmostEqual(carr(e, "h2").item(),
                               0.7651976865579666
                               - 0.088256964215677j, places=13)

    def test_recurrence_and_table_shape(self):
        # nu row against Z column is the documented table form:
        # entry (i,k) is besselj(nu(k), Z(i))
        e = env("t = besselj(0:2, [1; 2]); "
                "r = t(1,1) + t(1,3) - 2*t(1,2)")
        self.assertEqual(arr(e, "t").shape, (2, 3))
        self.assertAlmostEqual(arr(e, "r").item(), 0.0, places=13)
        self.assertAlmostEqual(arr(e, "t")[0, 1],
                               0.4400505857449335, places=14)

    def test_scaled_forms_avoid_overflow(self):
        e = env("big = besseli(0, 1000); "
                "s = besseli(0, 1000, 1); "
                "j = besselj(0, 1i, 1); "
                "k = besselk(0, 1, 1); "
                "h = besselh(0, 1, 1, 1)")
        self.assertTrue(math.isinf(arr(e, "big").item()))
        self.assertAlmostEqual(arr(e, "s").item(),
                               1.0 / math.sqrt(2 * math.pi * 1000),
                               delta=2e-6)
        self.assertAlmostEqual(carr(e, "j").item(),
                               math.exp(-1) * 1.2660658777520084,
                               places=13)
        self.assertAlmostEqual(arr(e, "k").item(),
                               math.e * 0.42102443824070834,
                               places=13)
        self.assertAlmostEqual(
            carr(e, "h").item(),
            np.exp(-1j) * (0.7651976865579666
                           + 0.088256964215677j), places=13)

    def test_ierr_second_output(self):
        e = env("[j, ie] = besselj(0, [1 2]); "
                "[b, be] = besseli(0, 1000)")
        np.testing.assert_array_equal(arr(e, "ie"), [[0, 0]])
        self.assertEqual(arr(e, "be").item(), 2)

    def test_errors(self):
        for src in ("a = bessely(-1, 1)",
                    "a = besselh(0, 3, 1)",
                    "a = besselj(0, 1, 2)",
                    "a = besselj([0 1], [1 2 3])",
                    "a = besseli(0)"):
            with self.assertRaises(EvalError):
                env(src)


class TestAiry(unittest.TestCase):
    def test_known_values_and_wronskian(self):
        e = env("ai = airy(0); aip = airy(1, 0); "
                "bi = airy(2, 0); bip = airy(3, 0); "
                "w = ai*bip - aip*bi")
        self.assertAlmostEqual(arr(e, "ai").item(),
                               0.3550280538878172, places=14)
        self.assertAlmostEqual(arr(e, "aip").item(),
                               -0.2588194037928068, places=14)
        self.assertAlmostEqual(arr(e, "bi").item(),
                               0.6149266274460007, places=14)
        self.assertAlmostEqual(arr(e, "bip").item(),
                               0.4482883573538264, places=14)
        self.assertAlmostEqual(arr(e, "w").item(),
                               1.0 / math.pi, places=13)

    def test_vector_scaled_and_ierr(self):
        e = env("v = airy([0 1]); "
                "[s, ie] = airy(0, 2, 1); "
                "u = airy(2, 2, 1)")
        self.assertEqual(arr(e, "v").shape, (1, 2))
        zeta = 2.0 / 3.0 * 2.0 ** 1.5
        self.assertAlmostEqual(
            arr(e, "s").item(),
            math.exp(zeta) * 0.03492413042327436, places=12)
        self.assertAlmostEqual(
            arr(e, "u").item(),
            math.exp(-zeta) * 3.2980949999782143, places=12)
        self.assertEqual(arr(e, "ie").item(), 0)

    def test_errors(self):
        for src in ("a = airy(4, 0)", "a = airy(0, 1, 2)",
                    "a = airy()"):
            with self.assertRaises(EvalError):
                env(src)


class TestLegendre(unittest.TestCase):
    def test_documented_example(self):
        e = env("p = legendre(2, 0:0.1:0.2)")
        np.testing.assert_allclose(
            arr(e, "p"),
            [[-0.5, -0.485, -0.44],
             [0.0, -0.29849623113198626, -0.5878775382679627],
             [3.0, 2.97, 2.88]], atol=1e-13)

    def test_scalar_and_normalizations(self):
        e = env("p = legendre(2, 0); "
                "s = legendre(1, 0:0.2:1, 'sch'); "
                "n = legendre(1, 0:0.2:1, 'norm'); "
                "u = legendre(1, 0:0.2:1, 'unnorm')")
        self.assertEqual(arr(e, "p").shape, (3, 1))
        np.testing.assert_allclose(arr(e, "p").ravel(),
                                   [-0.5, 0.0, 3.0], atol=1e-14)
        # documented: sch row m=1 is +sqrt(1-x^2), norm scales
        # m=0 by sqrt(3/2) and m=1 by -sqrt(3/4) of unnorm
        x = np.arange(0, 1.01, 0.2)
        np.testing.assert_allclose(arr(e, "s")[0], x, atol=1e-13)
        np.testing.assert_allclose(arr(e, "s")[1],
                                   np.sqrt(1 - x ** 2), atol=1e-13)
        np.testing.assert_allclose(arr(e, "n")[0],
                                   math.sqrt(1.5) * x, atol=1e-13)
        np.testing.assert_allclose(
            arr(e, "n")[1],
            math.sqrt(0.75) * np.sqrt(1 - x ** 2), atol=1e-13)
        np.testing.assert_allclose(arr(e, "u")[1],
                                   -np.sqrt(1 - x ** 2), atol=1e-13)

    def test_errors(self):
        for src in ("p = legendre(2, 1.5)",
                    "p = legendre(-1, 0)",
                    "p = legendre(2.5, 0)",
                    "p = legendre(2, 0, 'bogus')"):
            with self.assertRaises(EvalError):
                env(src)


class TestIncompleteAndErfcx(unittest.TestCase):
    def test_betainc_exact_and_upper(self):
        e = env("a = betainc(0.5, 2, 3); "
                "b = betainc(0.5, 2, 3, 'upper'); "
                "c = betainc([0 0.25 1], 1, 1); "
                "d = betainc(0.3, [1 2], 2)")
        self.assertAlmostEqual(arr(e, "a").item(), 0.6875,
                               places=14)
        self.assertAlmostEqual(arr(e, "b").item(), 0.3125,
                               places=14)
        np.testing.assert_allclose(arr(e, "c"),
                                   [[0, 0.25, 1]], atol=1e-14)
        # I_x(1,2) = 1-(1-x)^2 and I_x(2,2) = 3x^2-2x^3
        np.testing.assert_allclose(
            arr(e, "d"), [[1 - 0.7 ** 2, 3 * 0.09 - 2 * 0.027]],
            atol=1e-13)

    def test_gammainc_known_and_scaled(self):
        e = env("a = gammainc(1, 1); "
                "b = gammainc(1, 1, 'upper'); "
                "c = gammainc(1, 1, 'scaledlower'); "
                "d = gammainc(2, 2); "
                "f = gammainc([0 1], 1); "
                "g = gammainc(0, 2, 'scaledlower')")
        self.assertAlmostEqual(arr(e, "a").item(),
                               1 - math.exp(-1), places=14)
        self.assertAlmostEqual(arr(e, "b").item(), math.exp(-1),
                               places=14)
        self.assertAlmostEqual(arr(e, "c").item(), math.e - 1,
                               places=13)
        self.assertAlmostEqual(arr(e, "d").item(),
                               1 - 3 * math.exp(-2), places=14)
        np.testing.assert_allclose(
            arr(e, "f"), [[0, 1 - math.exp(-1)]], atol=1e-14)
        self.assertAlmostEqual(arr(e, "g").item(), 1.0, places=12)

    def test_erfcx_known(self):
        e = env("a = erfcx(0); b = erfcx(1); c = erfcx(-1); "
                "v = erfcx([0 1])")
        self.assertAlmostEqual(arr(e, "a").item(), 1.0, places=14)
        self.assertAlmostEqual(arr(e, "b").item(),
                               0.427583576155807, places=13)
        self.assertAlmostEqual(
            arr(e, "c").item(),
            math.e * (1 + math.erf(1)), places=12)
        self.assertEqual(arr(e, "v").shape, (1, 2))

    def test_errors(self):
        for src in ("a = betainc(1.5, 2, 3)",
                    "a = betainc(0.5, -1, 3)",
                    "a = betainc(0.5, 2, 3, 'bogus')",
                    "a = gammainc(1, -1)",
                    "a = gammainc(1, 1, 'bogus')",
                    "a = erfcx()"):
            with self.assertRaises(EvalError):
                env(src)


if __name__ == "__main__":
    unittest.main()
