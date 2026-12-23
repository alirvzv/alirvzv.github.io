#!/usr/bin/env python3
"""Guard for Plan-2 step 66: digital filter analysis family.

filtord, filternorm, isfir, isminphase, ismaxphase, isallpass,
islinphase and firtype were all undefined, so a real MATLAB
script that designed a filter with butter/fir1 and then checked
its order, norm or phase type died at the first call.
Definitions follow the MathWorks documentation: filtord is the
larger of the highest nonzero numerator and denominator powers
(sos form sums the section orders), filternorm is the 2-norm
(impulse-response energy, Parseval) or the infinity-norm (peak
frequency-response gain), isfir is a scalar denominator,
minimum phase is every pole and zero strictly inside the unit
circle, maximum phase is every pole inside and every zero
strictly outside (a zero on the circle is neither), allpass is
unit magnitude at every frequency (numerator the conjugate
reverse of the denominator up to a unit-magnitude gain, so a
pure delay qualifies), linear phase is an FIR filter with
symmetric or antisymmetric coefficients, and firtype is the
1-4 classification of a real linear-phase FIR filter.  The
phase checks accept (b), (b, a) and (sos) forms and an optional
tolerance (default eps^(2/3)) for deciding equality.

Witnesses are hand-computed: [3 1]/[1 0.5] has zero -1/3 and
pole -0.5 (minimum phase, the Octave documentation example);
[1 -2] has its zero at 2 (maximum phase); [1 -2.5 1] has zeros
2 and 0.5 (mixed, neither); [-0.5 1]/[1 -0.5] is allpass;
filternorm([3 4], 1) = 5, filternorm(1, [1 -0.5]) = 2/sqrt(3)
from the geometric impulse response, and its infinity-norm is
the DC gain 2.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def val(src, name="x"):
    return env(src)[name]


def num(src):
    return float(np.asarray(val(src), dtype=float).ravel()[0])


def flag(src):
    v = val(src)
    assert np.asarray(v).dtype == bool, f"not logical: {src}"
    return bool(np.asarray(v).ravel()[0])


class TestFiltord(unittest.TestCase):
    def test_ba_form(self):
        # Highest nonzero numerator power 2, denominator 1.
        self.assertEqual(num("x = filtord([1 2 3 0], [1 0.5]);"), 2)
        self.assertEqual(num("x = filtord([1 0 0], [1 0.5 0.25 0]);"), 2)
        self.assertEqual(num("x = filtord([1 2 3 4]);"), 3)
        self.assertEqual(num("x = filtord(1, [1 -0.5]);"), 1)
        self.assertEqual(num("x = filtord(2);"), 0)

    def test_sos_form(self):
        # Two first-order sections: total order 2.
        sos = "[1 0.5 0 1 -0.5 0; 1 0 0 1 0.25 0]"
        self.assertEqual(num(f"x = filtord({sos});"), 2)
        # A second-order section plus an identity section: order 2.
        sos = "[1 2 1 1 0 0; 1 0 0 1 0 0]"
        self.assertEqual(num(f"x = filtord({sos});"), 2)


class TestIsfir(unittest.TestCase):
    def test_forms(self):
        self.assertTrue(flag("x = isfir([1 2 1], 1);"))
        self.assertTrue(flag("x = isfir([1 2 1]);"))
        self.assertTrue(flag("x = isfir([1 2 1], [2 0 0]);"))
        self.assertFalse(flag("x = isfir([1 2 1], [1 0.5]);"))
        sos = "[1 2 1 1 0 0; 1 1 0 1 0 0]"
        self.assertTrue(flag(f"x = isfir({sos});"))
        sos = "[1 0 0 1 -0.5 0; 1 0 0 1 0 0]"
        self.assertFalse(flag(f"x = isfir({sos});"))


class TestPhase(unittest.TestCase):
    def test_minphase(self):
        self.assertTrue(flag("x = isminphase([3 1], [1 0.5]);"))
        self.assertTrue(flag("x = isminphase([2 -1]);"))
        self.assertFalse(flag("x = isminphase([1 -2]);"))
        # Zero on the unit circle: neither minimum nor maximum.
        self.assertFalse(flag("x = isminphase([1 -1]);"))
        self.assertFalse(flag("x = ismaxphase([1 -1]);"))
        # Unstable pole: not minimum phase.
        self.assertFalse(flag("x = isminphase(1, [1 -2]);"))

    def test_maxphase(self):
        self.assertTrue(flag("x = ismaxphase([1 -2]);"))
        self.assertTrue(flag("x = ismaxphase([-0.5 1], [1 -0.5]);"))
        self.assertFalse(flag("x = ismaxphase([2 -1]);"))
        # Mixed zeros 2 and 0.5: neither.
        self.assertFalse(flag("x = ismaxphase([1 -2.5 1]);"))
        self.assertFalse(flag("x = isminphase([1 -2.5 1]);"))
        # Zero outside but pole also outside: not maximum phase.
        self.assertFalse(flag("x = ismaxphase([1 -2], [1 -2]);"))

    def test_sos_and_tol(self):
        sos = "[3 1 0 1 0.5 0; 1 0 0 1 0 0]"
        self.assertTrue(flag(f"x = isminphase({sos});"))
        # Zero at 0.9999 is inside, but within tol = 1e-3 of the
        # unit circle it counts as on the circle: not minimum.
        self.assertTrue(flag("x = isminphase([1 -0.9999], [1 0.45]);"))
        self.assertFalse(
            flag("x = isminphase([1 -0.9999], [1 0.45], 1e-3);"))


class TestAllpassLinphase(unittest.TestCase):
    def test_allpass(self):
        self.assertTrue(flag("x = isallpass([-0.5 1], [1 -0.5]);"))
        self.assertTrue(flag("x = isallpass([0.5 -1], [1 -0.5]);"))
        self.assertTrue(flag("x = isallpass([0 1], 1);"))  # delay
        self.assertTrue(flag("x = isallpass(-1, 1);"))
        # Identical numerator and denominator: H = 1, unit gain.
        self.assertTrue(flag("x = isallpass([1 -0.5], [1 -0.5]);"))
        self.assertFalse(flag("x = isallpass([1 1], 1);"))
        self.assertFalse(flag("x = isallpass([2], 1);"))
        # Tolerance: 0.001 coefficient error passes at tol 0.01.
        self.assertFalse(flag("x = isallpass([-0.5 1.001], [1 -0.5]);"))
        self.assertTrue(
            flag("x = isallpass([-0.5 1.001], [1 -0.5], 0.01);"))

    def test_linphase(self):
        self.assertTrue(flag("x = islinphase([1 2 1]);"))
        self.assertTrue(flag("x = islinphase([1 0 -1]);"))
        self.assertTrue(flag("x = islinphase([1 1]);"))
        self.assertFalse(flag("x = islinphase([1 3 2]);"))
        # Symmetric numerator but a real denominator: not linear.
        self.assertFalse(flag("x = islinphase([1 2 1], [1 0.5]);"))
        sos = "[1 2 1 1 0 0; 1 1 0 1 0 0]"
        self.assertTrue(flag(f"x = islinphase({sos});"))

    def test_firtype(self):
        self.assertEqual(num("x = firtype([1 2 1]);"), 1)
        self.assertEqual(num("x = firtype([1 1]);"), 2)
        self.assertEqual(num("x = firtype([1 0 -1]);"), 3)
        self.assertEqual(num("x = firtype([1 -1]);"), 4)
        with self.assertRaises(EvalError):
            env("x = firtype([1 3 2]);")


class TestFilternorm(unittest.TestCase):
    def test_two_norm(self):
        self.assertAlmostEqual(num("x = filternorm([3 4], 1);"), 5.0,
                               delta=1e-12)
        # h(n) = 0.5^n: energy 1/(1-0.25) = 4/3.
        self.assertAlmostEqual(num("x = filternorm(1, [1 -0.5]);"),
                               2 / math.sqrt(3), delta=1e-12)
        self.assertAlmostEqual(
            num("x = filternorm(1, [1 -0.5], 2, 1e-6);"),
            2 / math.sqrt(3), delta=1e-12)
        # Allpass: unit magnitude, so the 2-norm is 1.
        self.assertAlmostEqual(
            num("x = filternorm([-0.5 1], [1 -0.5]);"), 1.0,
            delta=1e-12)
        # Pole on the unit circle: infinite energy.
        self.assertTrue(math.isinf(num("x = filternorm(1, [1 -1]);")))
        # SOS form: 1/((1-0.5z^-1)(1+0.25z^-1)) has impulse
        # response (2/3)0.5^n + (1/3)(-0.25)^n, energy 448/405.
        sos = "[1 0 0 1 -0.5 0; 1 0 0 1 0.25 0]"
        self.assertAlmostEqual(num(f"x = filternorm({sos});"),
                               math.sqrt(448 / 405), delta=1e-12)

    def test_inf_norm(self):
        # Peak at DC: 1/(1-0.5) = 2.
        self.assertAlmostEqual(num("x = filternorm(1, [1 -0.5], inf);"),
                               2.0, delta=1e-9)
        self.assertAlmostEqual(num("x = filternorm([1 1], 1, inf);"),
                               2.0, delta=1e-9)
        # Resonant poles at +-0.9i: peak 1/(1-0.81) at pi/2.
        self.assertAlmostEqual(
            num("x = filternorm(1, [1 0 0.81], inf);"),
            1 / 0.19, delta=1e-6)

    def test_errors(self):
        with self.assertRaises(EvalError):
            env("x = filternorm([1 1], 1, 1);")
        with self.assertRaises(EvalError):
            env("x = filtord([1 1], [0 1]);")
        with self.assertRaises(EvalError):
            env("x = isminphase([1 1], [1 0.5], -1);")


if __name__ == "__main__":
    unittest.main()
