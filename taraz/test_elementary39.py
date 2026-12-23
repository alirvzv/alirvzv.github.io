#!/usr/bin/env python3
"""Guard for Plan-2 step 39: elementary-math forms.

Differential probing against MathWorks' documented trigonometry /
discrete-math / special-function lists found the whole degree
trigonometry family, the reciprocal trig/hyperbolic functions and
their inverses, expm1/log1p/nthroot/realpow/reallog/realsqrt,
deg2rad/rad2deg and the coordinate conversions, the discrete
family factorial/nchoosek/perms/primes/isprime/factor, and the
special functions gamma/gammaln/beta/betaln/erf/erfc/erfinv/
erfcinv/psi all undefined, so a real MATLAB script working in
degrees, counting combinations, or evaluating a gamma function
died at the first call.  Witnesses are MathWorks' documented
exact values (sind(30)=1/2, cosd(90)=0, tand(45)=1, tand(90)=Inf,
factorial(0)=1, gamma(1/2)=sqrt(pi), erf(0)=0) and closed forms.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def val(src, name="x"):
    return run_source(src).env[name]


class TestDegreeTrig(unittest.TestCase):
    def test_exact_special_angles(self):
        x = val("x = sind([0 30 45 60 90 180 270 360 -90]);")
        self.assertTrue(np.array_equal(
            x, [[0, 0.5, math.sqrt(2) / 2, math.sqrt(3) / 2,
                 1, 0, -1, 0, -1]]))
        x = val("x = cosd([0 30 45 60 90 180 270]);")
        self.assertTrue(np.array_equal(
            x, [[1, math.sqrt(3) / 2, math.sqrt(2) / 2, 0.5,
                 0, -1, 0]]))
        self.assertEqual(val("x = tand(45);")[0, 0], 1.0)
        self.assertEqual(val("x = tand(0);")[0, 0], 0.0)
        self.assertTrue(np.isinf(val("x = tand(90);")[0, 0]))
        self.assertTrue(np.isinf(val("x = tand(270);")[0, 0]))
        # large exact multiples reduce exactly, not via radians
        self.assertEqual(val("x = sind(360000030);")[0, 0], 0.5)
        self.assertEqual(val("x = cosd(360000090);")[0, 0], 0.0)

    def test_reciprocal_degree(self):
        self.assertAlmostEqual(val("x = secd(60);")[0, 0], 2.0)
        self.assertAlmostEqual(val("x = cscd(30);")[0, 0], 2.0)
        self.assertAlmostEqual(val("x = cotd(45);")[0, 0], 1.0)
        self.assertTrue(np.isinf(val("x = secd(90);")[0, 0]))
        self.assertTrue(np.isinf(val("x = cscd(0);")[0, 0]))
        self.assertTrue(np.isinf(val("x = cotd(0);")[0, 0]))
        self.assertEqual(val("x = cotd(90);")[0, 0], 0.0)

    def test_inverse_degree(self):
        x = val("x = asind([0 0.5 1 -1]);")
        self.assertTrue(np.allclose(x, [[0, 30, 90, -90]]))
        x = val("x = acosd([1 0.5 0 -1]);")
        self.assertTrue(np.allclose(x, [[0, 60, 90, 180]]))
        x = val("x = atand([0 1 -1]);")
        self.assertTrue(np.allclose(x, [[0, 45, -45]]))
        self.assertAlmostEqual(val("x = atan2d(1, -1);")[0, 0], 135.0)
        self.assertAlmostEqual(val("x = atan2d(-1, 0);")[0, 0], -90.0)
        self.assertAlmostEqual(val("x = asecd(2);")[0, 0], 60.0)
        self.assertAlmostEqual(val("x = acscd(2);")[0, 0], 30.0)
        self.assertAlmostEqual(val("x = acotd(1);")[0, 0], 45.0)
        self.assertAlmostEqual(val("x = acotd(-1);")[0, 0], 135.0)
        # outside the real domain the result is complex, as in MATLAB
        x = val("x = asind(2);")
        self.assertTrue(np.iscomplexobj(x))
        self.assertAlmostEqual(x[0, 0].real, 90.0)

    def test_complex_degree(self):
        x = val("x = sind(30 + 0i);")
        self.assertAlmostEqual(complex(x[0, 0]).real, 0.5)
        x = val("x = sind(1i);")
        self.assertAlmostEqual(complex(x[0, 0]).imag,
                               math.sinh(math.pi / 180), places=12)


class TestReciprocalAndHyperbolic(unittest.TestCase):
    def test_reciprocal_radians(self):
        self.assertAlmostEqual(val("x = sec(0);")[0, 0], 1.0)
        self.assertAlmostEqual(val("x = csc(pi/2);")[0, 0], 1.0)
        self.assertAlmostEqual(val("x = cot(pi/4);")[0, 0], 1.0)
        self.assertAlmostEqual(val("x = asec(2);")[0, 0], math.pi / 3)
        self.assertAlmostEqual(val("x = acsc(2);")[0, 0], math.pi / 6)
        self.assertAlmostEqual(val("x = acot(0);")[0, 0], math.pi / 2)
        self.assertAlmostEqual(val("x = acot(-1);")[0, 0],
                               3 * math.pi / 4)

    def test_hyperbolic_inverses(self):
        self.assertAlmostEqual(val("x = asinh(1);")[0, 0],
                               math.asinh(1))
        self.assertAlmostEqual(val("x = acosh(2);")[0, 0],
                               math.acosh(2))
        self.assertAlmostEqual(val("x = atanh(0.5);")[0, 0],
                               math.atanh(0.5))
        self.assertAlmostEqual(val("x = coth(1);")[0, 0],
                               1 / math.tanh(1))
        self.assertAlmostEqual(val("x = sech(0);")[0, 0], 1.0)
        self.assertAlmostEqual(val("x = csch(1);")[0, 0],
                               1 / math.sinh(1))
        self.assertAlmostEqual(val("x = acoth(2);")[0, 0],
                               math.atanh(0.5))
        self.assertAlmostEqual(val("x = asech(1);")[0, 0], 0.0)
        self.assertAlmostEqual(val("x = acsch(1);")[0, 0],
                               math.asinh(1))
        # real input outside the domain promotes to complex
        x = val("x = acosh(0);")
        self.assertTrue(np.iscomplexobj(x))
        self.assertAlmostEqual(x[0, 0].imag, math.pi / 2)
        x = val("x = atanh(2);")
        self.assertTrue(np.iscomplexobj(x))


class TestExpLogRoot(unittest.TestCase):
    def test_expm1_log1p_accuracy(self):
        # the whole point: no cancellation at tiny arguments
        self.assertAlmostEqual(val("x = expm1(1e-16);")[0, 0], 1e-16,
                               delta=1e-32)
        self.assertAlmostEqual(val("x = log1p(1e-16);")[0, 0], 1e-16,
                               delta=1e-32)
        self.assertAlmostEqual(val("x = expm1(1);")[0, 0], math.e - 1)
        self.assertAlmostEqual(val("x = log1p(exp(1)-1);")[0, 0], 1.0)

    def test_nthroot(self):
        self.assertAlmostEqual(val("x = nthroot(27, 3);")[0, 0], 3.0)
        self.assertAlmostEqual(val("x = nthroot(-27, 3);")[0, 0], -3.0)
        self.assertAlmostEqual(val("x = nthroot(16, 4);")[0, 0], 2.0)
        x = val("x = nthroot([8 27], 3);")
        self.assertTrue(np.allclose(x, [[2, 3]]))
        with self.assertRaises(EvalError):
            val("x = nthroot(-16, 4);")
        with self.assertRaises(EvalError):
            val("x = nthroot(16, 0);")

    def test_real_variants_error_off_domain(self):
        self.assertAlmostEqual(val("x = realsqrt(4);")[0, 0], 2.0)
        self.assertAlmostEqual(val("x = reallog(exp(2));")[0, 0], 2.0)
        self.assertAlmostEqual(val("x = realpow(-2, 3);")[0, 0], -8.0)
        self.assertAlmostEqual(val("x = realpow(4, 0.5);")[0, 0], 2.0)
        for src in ("x = realsqrt(-4);", "x = reallog(-1);",
                    "x = realpow(-8, 1/3);"):
            with self.assertRaises(EvalError, msg=src):
                val(src)


class TestAngleAndCoordinates(unittest.TestCase):
    def test_deg_rad(self):
        self.assertAlmostEqual(val("x = deg2rad(180);")[0, 0], math.pi)
        self.assertAlmostEqual(val("x = rad2deg(pi);")[0, 0], 180.0)
        x = val("x = deg2rad([0 90 180]);")
        self.assertTrue(np.allclose(x, [[0, math.pi / 2, math.pi]]))

    def test_cart_pol_roundtrip(self):
        env = run_source("[th, r] = cart2pol(1, 1);").env
        self.assertAlmostEqual(env["th"][0, 0], math.pi / 4)
        self.assertAlmostEqual(env["r"][0, 0], math.sqrt(2))
        env = run_source("[x, y] = pol2cart(pi/4, sqrt(2));").env
        self.assertAlmostEqual(env["x"][0, 0], 1.0)
        self.assertAlmostEqual(env["y"][0, 0], 1.0)
        env = run_source("[th, r, z] = cart2pol(1, 1, 5);").env
        self.assertEqual(env["z"][0, 0], 5.0)
        env = run_source("[x, y, z] = pol2cart(pi/4, sqrt(2), 5);").env
        self.assertEqual(env["z"][0, 0], 5.0)

    def test_cart_sph_roundtrip(self):
        env = run_source("[az, el, r] = cart2sph(1, 0, 0);").env
        self.assertAlmostEqual(env["az"][0, 0], 0.0)
        self.assertAlmostEqual(env["el"][0, 0], 0.0)
        self.assertAlmostEqual(env["r"][0, 0], 1.0)
        env = run_source("[x, y, z] = sph2cart(0, pi/2, 2);").env
        self.assertAlmostEqual(env["x"][0, 0], 0.0)
        self.assertAlmostEqual(env["z"][0, 0], 2.0)
        env = run_source(
            "[az, el, r] = cart2sph(1, 1, 1);"
            "[x, y, z] = sph2cart(az, el, r);").env
        self.assertTrue(np.allclose(
            [env["x"][0, 0], env["y"][0, 0], env["z"][0, 0]],
            [1, 1, 1]))


class TestDiscrete(unittest.TestCase):
    def test_factorial(self):
        x = val("x = factorial([0 1 5 10]);")
        self.assertTrue(np.array_equal(
            x, [[1, 1, 120, 3628800]]))
        self.assertTrue(np.isinf(val("x = factorial(171);")[0, 0]))
        with self.assertRaises(EvalError):
            val("x = factorial(-1);")
        with self.assertRaises(EvalError):
            val("x = factorial(2.5);")

    def test_nchoosek_scalar_and_vector(self):
        self.assertEqual(val("x = nchoosek(5, 2);")[0, 0], 10.0)
        self.assertEqual(val("x = nchoosek(10, 0);")[0, 0], 1.0)
        self.assertEqual(val("x = nchoosek(52, 5);")[0, 0], 2598960.0)
        x = val("x = nchoosek(1:4, 2);")
        self.assertTrue(np.array_equal(
            x, [[1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]]))
        x = val("x = nchoosek([10 20 30], 3);")
        self.assertTrue(np.array_equal(x, [[10, 20, 30]]))
        with self.assertRaises(EvalError):
            val("x = nchoosek(3, 5);")

    def test_perms_matlab_order(self):
        x = val("x = perms(1:3);")
        self.assertTrue(np.array_equal(x, [
            [3, 2, 1], [3, 1, 2], [2, 3, 1],
            [2, 1, 3], [1, 3, 2], [1, 2, 3]]))
        x = val("x = perms([10 20]);")
        self.assertTrue(np.array_equal(x, [[20, 10], [10, 20]]))

    def test_primes_isprime_factor(self):
        x = val("x = primes(20);")
        self.assertTrue(np.array_equal(
            x, [[2, 3, 5, 7, 11, 13, 17, 19]]))
        self.assertEqual(val("x = primes(1);").size, 0)
        x = val("x = isprime([0 1 2 3 4 17 100]);")
        self.assertEqual(x.dtype, bool)
        self.assertTrue(np.array_equal(
            x, [[False, False, True, True, False, True, False]]))
        x = val("x = factor(360);")
        self.assertTrue(np.array_equal(x, [[2, 2, 2, 3, 3, 5]]))
        self.assertTrue(np.array_equal(val("x = factor(13);"),
                                       [[13]]))
        self.assertTrue(np.array_equal(val("x = factor(1);"), [[1]]))
        with self.assertRaises(EvalError):
            val("x = factor(0);")


class TestSpecial(unittest.TestCase):
    def test_gamma_family(self):
        self.assertAlmostEqual(val("x = gamma(0.5);")[0, 0],
                               math.sqrt(math.pi))
        self.assertAlmostEqual(val("x = gamma(5);")[0, 0], 24.0)
        self.assertAlmostEqual(val("x = gamma(-0.5);")[0, 0],
                               -2 * math.sqrt(math.pi))
        self.assertTrue(np.isinf(val("x = gamma(0);")[0, 0]))
        self.assertAlmostEqual(val("x = gammaln(5);")[0, 0],
                               math.log(24))
        self.assertAlmostEqual(val("x = beta(2, 3);")[0, 0], 1 / 12)
        self.assertAlmostEqual(val("x = betaln(2, 3);")[0, 0],
                               math.log(1 / 12))
        x = val("x = gamma([0.5 1 1.5]);")
        self.assertTrue(np.allclose(
            x, [[math.sqrt(math.pi), 1, math.sqrt(math.pi) / 2]]))

    def test_erf_family(self):
        self.assertEqual(val("x = erf(0);")[0, 0], 0.0)
        self.assertAlmostEqual(val("x = erf(1);")[0, 0],
                               0.8427007929497149)
        self.assertAlmostEqual(val("x = erfc(0);")[0, 0], 1.0)
        self.assertAlmostEqual(val("x = erfinv(erf(0.7));")[0, 0], 0.7)
        self.assertAlmostEqual(val("x = erfcinv(erfc(0.7));")[0, 0],
                               0.7)
        self.assertTrue(np.isinf(val("x = erfinv(1);")[0, 0]))

    def test_psi(self):
        # psi(1) = -Euler-Mascheroni; psi(1, x) is trigamma
        self.assertAlmostEqual(val("x = psi(1);")[0, 0],
                               -0.5772156649015329)
        self.assertAlmostEqual(val("x = psi(1, 1);")[0, 0],
                               math.pi ** 2 / 6)
        self.assertAlmostEqual(val("x = psi(2);")[0, 0],
                               1 - 0.5772156649015329)


if __name__ == "__main__":
    unittest.main()
