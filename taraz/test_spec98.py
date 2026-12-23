#!/usr/bin/env python3
"""Guard for Plan-2 step 98: elliptic and integral special functions.

ellipke, ellipj, ellipkinc, ellipeinc, expint, sinint, cosint,
fresnelc, fresnels, dawson, erfi, betaincinv and gammaincinv were
all undefined, so a documented MathWorks special-functions script
died at the first call even though besselj, betainc and gammainc
arrived in step 97.

Witnesses are hand-known values and identities, not the
implementation: K(0) = E(0) = pi/2, K(1) = Inf, E(1) = 1,
K(0.5) = 1.8540746773013719, E(0.5) = 1.3506438810476755;
ellipj with m = 0 is sin/cos/1 and with m = 1 is tanh/sech/sech,
and sn^2 + cn^2 = 1 with dn^2 + m*sn^2 = 1; the incomplete
integrals at phi = pi/2 are the complete ones;
expint(1) = 0.21938393439552027 and expint(-1) =
-1.8951178163559368 - i*pi (Ei(1) on the branch cut);
sinint(1) = 0.946083070367183, cosint(1) = 0.337403922900968,
sinint(Inf) = pi/2; fresnelc(1) = 0.779893400376823,
fresnels(1) = 0.438259147390355, both 0.5 at Inf and odd;
dawson(1) = 0.5380795069127684 and odd; erfi(1) =
1.6504257587975429 and erfi(i) = i*erf(1);
betaincinv(0.6875,2,3) = 0.5 exactly (step 97's betainc witness
inverted) and gammaincinv(1-exp(-1),1) = 1.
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


class TestEllipke(unittest.TestCase):
    def test_complete_values(self):
        e = env("[k0, e0] = ellipke(0); [k1, e1] = ellipke(1); "
                "[kh, eh] = ellipke(0.5); k = ellipke([0 0.5])")
        self.assertAlmostEqual(arr(e, "k0").item(), math.pi / 2,
                               places=14)
        self.assertAlmostEqual(arr(e, "e0").item(), math.pi / 2,
                               places=14)
        self.assertTrue(math.isinf(arr(e, "k1").item()))
        self.assertAlmostEqual(arr(e, "e1").item(), 1.0, places=14)
        self.assertAlmostEqual(arr(e, "kh").item(),
                               1.8540746773013719, places=13)
        self.assertAlmostEqual(arr(e, "eh").item(),
                               1.3506438810476755, places=13)
        np.testing.assert_allclose(
            arr(e, "k"), [[math.pi / 2, 1.8540746773013719]],
            rtol=0, atol=1e-13)

    def test_errors(self):
        for src in ("a = ellipke(-0.1)", "a = ellipke(1.1)",
                    "a = ellipke()", "a = ellipke(0.5, -1)"):
            with self.assertRaises(EvalError):
                env(src)


class TestEllipj(unittest.TestCase):
    def test_degenerate_parameters(self):
        e = env("[s0, c0, d0] = ellipj(1, 0); "
                "[s1, c1, d1] = ellipj(1, 1); "
                "[sz, cz, dz] = ellipj(0, 0.5)")
        self.assertAlmostEqual(arr(e, "s0").item(), math.sin(1),
                               places=14)
        self.assertAlmostEqual(arr(e, "c0").item(), math.cos(1),
                               places=14)
        self.assertAlmostEqual(arr(e, "d0").item(), 1.0, places=14)
        self.assertAlmostEqual(arr(e, "s1").item(), math.tanh(1),
                               places=13)
        self.assertAlmostEqual(arr(e, "c1").item(),
                               1.0 / math.cosh(1), places=13)
        self.assertAlmostEqual(arr(e, "d1").item(),
                               1.0 / math.cosh(1), places=13)
        self.assertEqual(arr(e, "sz").item(), 0.0)
        self.assertEqual(arr(e, "cz").item(), 1.0)
        self.assertEqual(arr(e, "dz").item(), 1.0)

    def test_identities_and_broadcast(self):
        e = env("[sn, cn, dn] = ellipj([0.5 1 2], 0.5); "
                "i1 = sn.^2 + cn.^2; i2 = dn.^2 + 0.5*sn.^2; "
                "[sb, cb, db] = ellipj(1, [0 0.5 1])")
        np.testing.assert_allclose(arr(e, "i1"), [[1, 1, 1]],
                                   rtol=0, atol=1e-13)
        np.testing.assert_allclose(arr(e, "i2"), [[1, 1, 1]],
                                   rtol=0, atol=1e-13)
        self.assertAlmostEqual(arr(e, "sn")[0, 1],
                               0.8030018248956439, places=13)
        self.assertEqual(arr(e, "sb").shape, (1, 3))
        self.assertAlmostEqual(arr(e, "sb")[0, 0], math.sin(1),
                               places=14)
        self.assertAlmostEqual(arr(e, "sb")[0, 2], math.tanh(1),
                               places=13)

    def test_errors(self):
        for src in ("a = ellipj(1, 2)", "a = ellipj(1)",
                    "a = ellipj([1 2], [0.1 0.2 0.3])"):
            with self.assertRaises(EvalError):
                env(src)


class TestEllipInc(unittest.TestCase):
    def test_incomplete_at_quarter_period(self):
        e = env("f = ellipkinc(pi/2, 0.5); "
                "g = ellipeinc(pi/2, 0.5); "
                "f0 = ellipkinc(0, 0.5); g0 = ellipeinc(0, 0.5); "
                "fh = ellipkinc(pi/6, 0); gh = ellipeinc(pi/6, 0)")
        self.assertAlmostEqual(arr(e, "f").item(),
                               1.8540746773013719, places=13)
        self.assertAlmostEqual(arr(e, "g").item(),
                               1.3506438810476755, places=13)
        self.assertEqual(arr(e, "f0").item(), 0.0)
        self.assertEqual(arr(e, "g0").item(), 0.0)
        # m = 0: both integrals are phi itself
        self.assertAlmostEqual(arr(e, "fh").item(), math.pi / 6,
                               places=13)
        self.assertAlmostEqual(arr(e, "gh").item(), math.pi / 6,
                               places=13)

    def test_errors(self):
        for src in ("a = ellipkinc(1, -1)", "a = ellipeinc(1, 2)",
                    "a = ellipkinc(1)"):
            with self.assertRaises(EvalError):
                env(src)


class TestExpint(unittest.TestCase):
    def test_values_and_branch_cut(self):
        e = env("a = expint(1); b = expint(0); c = expint(-1); "
                "d = expint(Inf); v = expint([1 2])")
        self.assertAlmostEqual(arr(e, "a").item(),
                               0.21938393439552027, places=14)
        self.assertTrue(math.isinf(arr(e, "b").item()))
        self.assertAlmostEqual(carr(e, "c").item(),
                               -1.8951178163559368 - math.pi * 1j,
                               places=13)
        self.assertEqual(arr(e, "d").item(), 0.0)
        self.assertEqual(arr(e, "v").shape, (1, 2))


class TestSinCosInt(unittest.TestCase):
    def test_values(self):
        e = env("s = sinint(1); c = cosint(1); "
                "si = sinint(Inf); ci = cosint(Inf); "
                "sn = sinint(-1); s0 = sinint(0)")
        self.assertAlmostEqual(arr(e, "s").item(),
                               0.946083070367183, places=13)
        self.assertAlmostEqual(arr(e, "c").item(),
                               0.337403922900968, places=13)
        self.assertAlmostEqual(arr(e, "si").item(), math.pi / 2,
                               places=13)
        self.assertEqual(arr(e, "ci").item(), 0.0)
        self.assertAlmostEqual(arr(e, "sn").item(),
                               -0.946083070367183, places=13)
        self.assertEqual(arr(e, "s0").item(), 0.0)


class TestFresnel(unittest.TestCase):
    def test_values(self):
        e = env("c = fresnelc(1); s = fresnels(1); "
                "ci = fresnelc(Inf); si = fresnels(Inf); "
                "cn = fresnelc(-1); c0 = fresnelc(0)")
        self.assertAlmostEqual(arr(e, "c").item(),
                               0.779893400376823, places=13)
        self.assertAlmostEqual(arr(e, "s").item(),
                               0.438259147390355, places=13)
        self.assertAlmostEqual(arr(e, "ci").item(), 0.5, places=13)
        self.assertAlmostEqual(arr(e, "si").item(), 0.5, places=13)
        self.assertAlmostEqual(arr(e, "cn").item(),
                               -0.779893400376823, places=13)
        self.assertEqual(arr(e, "c0").item(), 0.0)


class TestDawsonErfi(unittest.TestCase):
    def test_values(self):
        e = env("d = dawson(1); dn = dawson(-1); d0 = dawson(0); "
                "f = erfi(1); fi = erfi(1i); f0 = erfi(0)")
        self.assertAlmostEqual(arr(e, "d").item(),
                               0.5380795069127684, places=13)
        self.assertAlmostEqual(arr(e, "dn").item(),
                               -0.5380795069127684, places=13)
        self.assertEqual(arr(e, "d0").item(), 0.0)
        self.assertAlmostEqual(arr(e, "f").item(),
                               1.6504257587975429, places=13)
        # erfi(i) = i*erf(1), erf(1) = 0.8427007929497149
        self.assertAlmostEqual(carr(e, "fi").item(),
                               0.8427007929497149j, places=13)
        self.assertEqual(arr(e, "f0").item(), 0.0)


class TestInverseIncomplete(unittest.TestCase):
    def test_betaincinv(self):
        e = env("x = betaincinv(0.6875, 2, 3); "
                "xu = betaincinv(0.3125, 2, 3, 'upper'); "
                "x0 = betaincinv(0, 2, 3); x1 = betaincinv(1, 2, 3); "
                "r = betainc(betaincinv(0.3, 2, 5), 2, 5)")
        self.assertAlmostEqual(arr(e, "x").item(), 0.5, places=12)
        self.assertAlmostEqual(arr(e, "xu").item(), 0.5, places=12)
        self.assertEqual(arr(e, "x0").item(), 0.0)
        self.assertEqual(arr(e, "x1").item(), 1.0)
        self.assertAlmostEqual(arr(e, "r").item(), 0.3, places=12)

    def test_gammaincinv(self):
        e = env("x = gammaincinv(1 - exp(-1), 1); "
                "xu = gammaincinv(exp(-1), 1, 'upper'); "
                "x0 = gammaincinv(0, 2); "
                "r = gammainc(gammaincinv(0.4, 3), 3)")
        self.assertAlmostEqual(arr(e, "x").item(), 1.0, places=12)
        self.assertAlmostEqual(arr(e, "xu").item(), 1.0, places=12)
        self.assertEqual(arr(e, "x0").item(), 0.0)
        self.assertAlmostEqual(arr(e, "r").item(), 0.4, places=12)

    def test_errors(self):
        for src in ("a = betaincinv(1.5, 2, 3)",
                    "a = betaincinv(0.5, -2, 3)",
                    "a = betaincinv(0.5, 2, 3, 'side')",
                    "a = gammaincinv(-0.1, 2)",
                    "a = gammaincinv(0.5, 0)",
                    "a = gammaincinv(0.5)"):
            with self.assertRaises(EvalError):
                env(src)


if __name__ == "__main__":
    unittest.main()
