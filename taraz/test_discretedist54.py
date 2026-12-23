#!/usr/bin/env python3
"""Guard for Plan-2 step 54: remaining discrete distributions + frnd.

Differential probing against MathWorks' documented forms found the
negative-binomial (nbinpdf/nbincdf/nbininv/nbinrnd), discrete-uniform
(unidpdf/unidcdf/unidinv/unidrnd) and multinomial (mnpdf/mnrnd)
families undefined, and frnd missing although fpdf/fcdf/finv existed
-- eleven functions -- so a real MATLAB script modelling defect counts
before r good units, a fair die, category counts, or F-ratio samples
died at the first call.  Witnesses are hand-computed from the
documented definitions: nbinpdf(0,r,p)=p^r, r=1 collapses onto the
geometric, unid is 1/N on 1..N, mnpdf carries the multinomial
coefficient, mnrnd rows sum to n, and frnd mean is d2/(d2-2).
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def val(src, name="y"):
    return env(src)[name][0, 0]


class TestNegativeBinomial(unittest.TestCase):
    def test_hand_values(self):
        # P(X=0) = p^r ; P(X=2) = C(4,2) p^3 (1-p)^2 = 6/32
        self.assertAlmostEqual(val("y = nbinpdf(0, 3, 0.5);"), 0.125)
        self.assertAlmostEqual(val("y = nbinpdf(2, 3, 0.5);"), 0.1875)
        self.assertAlmostEqual(val("y = nbincdf(0, 3, 0.5);"), 0.125)
        # cdf(2) = 0.125 + 3/16 + 6/32 = 0.5 exactly
        self.assertAlmostEqual(val("y = nbincdf(2, 3, 0.5);"), 0.5)
        self.assertEqual(val("y = nbinpdf(-1, 3, 0.5);"), 0.0)
        self.assertEqual(val("y = nbinpdf(1.5, 3, 0.5);"), 0.0)
        self.assertEqual(val("y = nbincdf(-1, 3, 0.5);"), 0.0)

    def test_r1_is_geometric_and_inv(self):
        for x in (0, 1, 4):
            self.assertAlmostEqual(
                val(f"y = nbinpdf({x}, 1, 0.3);"),
                val(f"y = geopdf({x}, 0.3);"), places=13)
            self.assertAlmostEqual(
                val(f"y = nbincdf({x}, 1, 0.3);"),
                val(f"y = geocdf({x}, 0.3);"), places=13)
        # smallest x with cdf >= prob: cdf(0)=0.125, cdf(2)=0.5
        self.assertEqual(val("y = nbininv(0.125, 3, 0.5);"), 0.0)
        self.assertEqual(val("y = nbininv(0.5, 3, 0.5);"), 2.0)
        self.assertEqual(val("y = nbininv(0, 3, 0.5);"), 0.0)
        self.assertTrue(math.isinf(val("y = nbininv(1, 3, 0.5);")))

    def test_rnd_seeded_mean(self):
        e = env("rng(7); a = nbinrnd(4, 0.25, 1, 8000);"
                "rng(7); b = nbinrnd(4, 0.25, 1, 8000);")
        self.assertTrue(np.array_equal(e["a"], e["b"]))
        self.assertTrue(np.all(e["a"] >= 0))
        self.assertTrue(np.all(e["a"] == np.floor(e["a"])))
        # mean r(1-p)/p = 12, var r(1-p)/p^2 = 48
        self.assertAlmostEqual(float(np.mean(e["a"])), 12.0, delta=0.5)
        self.assertAlmostEqual(float(np.var(e["a"])), 48.0, delta=6.0)
        with self.assertRaises(EvalError):
            run_source("y = nbinpdf(1, 0, 0.5);")
        with self.assertRaises(EvalError):
            run_source("y = nbinpdf(1, 3, 1.5);")
        with self.assertRaises(EvalError):
            run_source("y = nbininv(-0.1, 3, 0.5);")


class TestDiscreteUniform(unittest.TestCase):
    def test_hand_values(self):
        self.assertAlmostEqual(val("y = unidpdf(3, 6);"), 1 / 6)
        self.assertEqual(val("y = unidpdf(0, 6);"), 0.0)
        self.assertEqual(val("y = unidpdf(7, 6);"), 0.0)
        self.assertEqual(val("y = unidpdf(2.5, 6);"), 0.0)
        self.assertAlmostEqual(val("y = unidcdf(3, 6);"), 0.5)
        self.assertAlmostEqual(val("y = unidcdf(3.9, 6);"), 0.5)
        self.assertEqual(val("y = unidcdf(0, 6);"), 0.0)
        self.assertEqual(val("y = unidcdf(99, 6);"), 1.0)
        self.assertEqual(val("y = unidinv(0.5, 6);"), 3.0)
        self.assertEqual(val("y = unidinv(0, 6);"), 1.0)
        self.assertEqual(val("y = unidinv(1, 6);"), 6.0)
        self.assertEqual(val("y = unidinv(0.51, 6);"), 4.0)

    def test_rnd_seeded_mean(self):
        e = env("rng(3); a = unidrnd(6, 1, 12000);"
                "rng(3); b = unidrnd(6, 1, 12000);")
        self.assertTrue(np.array_equal(e["a"], e["b"]))
        self.assertGreaterEqual(float(np.min(e["a"])), 1.0)
        self.assertLessEqual(float(np.max(e["a"])), 6.0)
        # mean (N+1)/2 = 3.5
        self.assertAlmostEqual(float(np.mean(e["a"])), 3.5, delta=0.1)
        with self.assertRaises(EvalError):
            run_source("y = unidpdf(1, 0);")
        with self.assertRaises(EvalError):
            run_source("y = unidrnd(2.5);")


class TestMultinomial(unittest.TestCase):
    def test_hand_values(self):
        # 3!/(2!1!) * 0.5^3 = 0.375 ; 3! * (1/3)^3 = 2/9
        self.assertAlmostEqual(
            val("y = mnpdf([2 1], [0.5 0.5]);"), 0.375)
        self.assertAlmostEqual(
            val("y = mnpdf([1 1 1], [1/3 1/3 1/3]);"), 2 / 9)
        # rows of x are separate observations -> column of densities
        e = env("y = mnpdf([2 1; 3 0], [0.5 0.5]);")
        self.assertEqual(e["y"].shape, (2, 1))
        self.assertAlmostEqual(e["y"][1, 0], 0.125)
        # zero-probability category with a count kills the density;
        # with zero count it does not
        self.assertEqual(val("y = mnpdf([1 1], [1 0]);"), 0.0)
        self.assertEqual(val("y = mnpdf([2 0], [1 0]);"), 1.0)

    def test_rnd_rows_sum_and_mean(self):
        e = env("rng(5); a = mnrnd(20, [0.2 0.3 0.5], 4000);"
                "rng(5); b = mnrnd(20, [0.2 0.3 0.5], 4000);")
        self.assertTrue(np.array_equal(e["a"], e["b"]))
        self.assertEqual(e["a"].shape, (4000, 3))
        self.assertTrue(np.all(np.sum(e["a"], axis=1) == 20))
        # column means n*p = [4 6 10]
        means = np.mean(e["a"], axis=0)
        for got, want in zip(means, (4.0, 6.0, 10.0)):
            self.assertAlmostEqual(float(got), want, delta=0.3)
        e = env("rng(5); a = mnrnd(10, [0.5 0.5]);")
        self.assertEqual(e["a"].shape, (1, 2))
        self.assertEqual(float(np.sum(e["a"])), 10.0)
        with self.assertRaises(EvalError):
            run_source("y = mnpdf([1 1], [0.4 0.4]);")
        with self.assertRaises(EvalError):
            run_source("y = mnrnd(10, [0.5 0.6]);")
        with self.assertRaises(EvalError):
            run_source("y = mnpdf([1 -1], [0.5 0.5]);")


class TestFRnd(unittest.TestCase):
    def test_seeded_mean_and_support(self):
        e = env("rng(11); a = frnd(5, 20, 1, 8000);"
                "rng(11); b = frnd(5, 20, 1, 8000);")
        self.assertTrue(np.array_equal(e["a"], e["b"]))
        self.assertTrue(np.all(e["a"] >= 0))
        # mean d2/(d2-2) = 20/18
        self.assertAlmostEqual(float(np.mean(e["a"])), 20 / 18,
                               delta=0.08)
        # median near fcdf 0.5 point: fraction below finv(0.5) ~ 0.5
        e = env("rng(11); a = frnd(5, 20, 1, 8000);"
                "m = finv(0.5, 5, 20);")
        frac = float(np.mean(e["a"] <= e["m"][0, 0]))
        self.assertAlmostEqual(frac, 0.5, delta=0.04)
        with self.assertRaises(EvalError):
            run_source("y = frnd(0, 20);")
        with self.assertRaises(EvalError):
            run_source("y = frnd(5);")


if __name__ == "__main__":
    unittest.main()
