#!/usr/bin/env python3
"""Guard for Plan-2 step 53: noncentral distributions.

Differential probing against MathWorks' documented forms found the
whole noncentral t / F / chi-square family (nct*, ncf*, ncx2*,
pdf/cdf/inv/rnd each) undefined -- twelve functions -- so a real
MATLAB power-analysis script (the sample-size staple of industrial
engineering experiments) died at the first call even though the
central tpdf/fpdf/chi2pdf existed.  Witnesses are hand-computed
from the documented definitions: zero noncentrality collapses each
family onto its central form, ncx2 mean is nu+delta, nct median
shifts with delta, and the square of a noncentral t is a noncentral
F(1, nu, delta^2).
"""
import math
import unittest

import numpy as np
from scipy import stats

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def val(src, name="y"):
    return env(src)[name][0, 0]


class TestNoncentralT(unittest.TestCase):
    def test_zero_delta_is_central_t(self):
        self.assertAlmostEqual(val("y = nctpdf(1.5, 7, 0);"),
                               val("y = tpdf(1.5, 7);"), places=13)
        self.assertAlmostEqual(val("y = nctcdf(-0.5, 7, 0);"),
                               val("y = tcdf(-0.5, 7);"), places=13)
        self.assertAlmostEqual(val("y = nctinv(0.9, 7, 0);"),
                               val("y = tinv(0.9, 7);"), places=11)

    def test_delta_shifts_and_roundtrip(self):
        # median of nct(nu, delta) sits near delta, above zero
        med = val("y = nctinv(0.5, 10, 2);")
        self.assertGreater(med, 1.8)
        self.assertLess(med, 2.2)
        self.assertAlmostEqual(val("y = nctcdf(nctinv(0.8, 9, 1.5),"
                                   " 9, 1.5);"), 0.8, places=11)
        # P(T <= 0) for delta>0 is below one half
        self.assertLess(val("y = nctcdf(0, 10, 2);"), 0.5)
        self.assertAlmostEqual(val("y = nctcdf(0, 10, 2);"),
                               stats.nct.cdf(0, 10, 2), places=13)

    def test_rnd_seeded_mean(self):
        e = env("rng(7); a = nctrnd(10, 2, 1, 4000);"
                "rng(7); b = nctrnd(10, 2, 1, 4000);")
        self.assertTrue(np.array_equal(e["a"], e["b"]))
        # mean = delta*sqrt(nu/2)*Gamma((nu-1)/2)/Gamma(nu/2) ~ 2.084
        self.assertAlmostEqual(float(np.mean(e["a"])), 2.084, delta=0.1)
        with self.assertRaises(EvalError):
            run_source("y = nctpdf(1, -3, 0);")
        with self.assertRaises(EvalError):
            run_source("y = nctinv(1.5, 7, 0);")


class TestNoncentralF(unittest.TestCase):
    def test_zero_delta_is_central_f(self):
        self.assertAlmostEqual(val("y = ncfpdf(2, 3, 12, 0);"),
                               val("y = fpdf(2, 3, 12);"), places=13)
        self.assertAlmostEqual(val("y = ncfcdf(2, 3, 12, 0);"),
                               val("y = fcdf(2, 3, 12);"), places=13)
        self.assertAlmostEqual(val("y = ncfinv(0.95, 3, 12, 0);"),
                               val("y = finv(0.95, 3, 12);"), places=10)

    def test_power_and_t_square_identity(self):
        # power grows with noncentrality at a fixed critical value
        crit = val("y = finv(0.95, 2, 20);")
        p0 = 1 - val(f"y = ncfcdf({crit!r}, 2, 20, 0);")
        p1 = 1 - val(f"y = ncfcdf({crit!r}, 2, 20, 10);")
        self.assertAlmostEqual(p0, 0.05, places=10)
        self.assertGreater(p1, 0.7)
        # T^2 ~ F(1, nu, delta^2): P(T^2<=4)=P(-2<=T<=2)
        lhs = val("y = ncfcdf(4, 1, 9, 2.25);")
        rhs = (val("y = nctcdf(2, 9, 1.5);")
               - val("y = nctcdf(-2, 9, 1.5);"))
        self.assertAlmostEqual(lhs, rhs, places=11)
        self.assertAlmostEqual(val("y = ncfcdf(ncfinv(0.9, 3, 15, 5),"
                                   " 3, 15, 5);"), 0.9, places=11)

    def test_support_and_rnd(self):
        e = env("y = ncfpdf([-1 0], 3, 12, 4);")
        self.assertEqual(e["y"].ravel().tolist(), [0.0, 0.0])
        self.assertEqual(val("y = ncfcdf(-1, 3, 12, 4);"), 0.0)
        self.assertEqual(val("y = ncfinv(0, 3, 12, 4);"), 0.0)
        self.assertTrue(math.isinf(val("y = ncfinv(1, 3, 12, 4);")))
        e = env("rng(3); a = ncfrnd(3, 20, 6, 1, 4000);")
        self.assertTrue(np.all(e["a"] >= 0))
        # mean = nu2*(nu1+delta)/(nu1*(nu2-2)) = 20*9/(3*18) = 10/3
        self.assertAlmostEqual(float(np.mean(e["a"])), 10 / 3,
                               delta=0.25)
        with self.assertRaises(EvalError):
            run_source("y = ncfpdf(1, 3, 12, -1);")


class TestNoncentralChi2(unittest.TestCase):
    def test_zero_delta_is_central_chi2(self):
        self.assertAlmostEqual(val("y = ncx2pdf(5, 4, 0);"),
                               val("y = chi2pdf(5, 4);"), places=13)
        self.assertAlmostEqual(val("y = ncx2cdf(5, 4, 0);"),
                               val("y = chi2cdf(5, 4);"), places=13)
        self.assertAlmostEqual(val("y = ncx2inv(0.95, 4, 0);"),
                               val("y = chi2inv(0.95, 4);"), places=10)

    def test_mean_var_and_roundtrip(self):
        e = env("rng(11); a = ncx2rnd(4, 3, 1, 8000);"
                "rng(11); b = ncx2rnd(4, 3, 1, 8000);")
        self.assertTrue(np.array_equal(e["a"], e["b"]))
        self.assertTrue(np.all(e["a"] >= 0))
        # mean nu+delta = 7, var 2*(nu+2*delta) = 20
        self.assertAlmostEqual(float(np.mean(e["a"])), 7.0, delta=0.2)
        self.assertAlmostEqual(float(np.var(e["a"])), 20.0, delta=2.0)
        self.assertAlmostEqual(val("y = ncx2cdf(ncx2inv(0.9, 5, 4),"
                                   " 5, 4);"), 0.9, places=11)
        # stochastic shift: cdf at fixed x falls as delta grows
        self.assertLess(val("y = ncx2cdf(8, 4, 6);"),
                        val("y = ncx2cdf(8, 4, 0);"))

    def test_support_and_errors(self):
        e = env("y = ncx2pdf([-2 0], 4, 3);")
        self.assertEqual(e["y"][0, 0], 0.0)
        self.assertEqual(val("y = ncx2cdf(-1, 4, 3);"), 0.0)
        self.assertEqual(val("y = ncx2inv(0, 4, 3);"), 0.0)
        self.assertTrue(math.isinf(val("y = ncx2inv(1, 4, 3);")))
        with self.assertRaises(EvalError):
            run_source("y = ncx2pdf(1, 4, -2);")
        with self.assertRaises(EvalError):
            run_source("y = ncx2rnd(0, 3);")
        with self.assertRaises(EvalError):
            run_source("y = ncfrnd(3, 12);")


if __name__ == "__main__":
    unittest.main()
