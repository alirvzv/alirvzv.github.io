#!/usr/bin/env python3
"""Guard for Plan-2 step 52: Rayleigh and extreme-value distributions.

Differential probing against MathWorks' documented forms found the
whole Rayleigh / extreme-value (ev) / generalized extreme-value
(gev) / generalized Pareto (gp) pdf-cdf-inv-rnd family, plus
raylfit/evfit/gpfit, undefined -- 19 functions -- so a real MATLAB
script modelling wind speeds, flood maxima or exceedances over a
threshold (reliability and risk staples in industrial engineering)
died at the first call even though wblpdf and fitdist existed.
Witnesses are hand-computed from the documented definitions:
raylcdf(b,b) = 1-exp(-1/2), evcdf(mu,mu,sigma) = 1-exp(-1),
gevcdf at k=0 is the Gumbel-maxima cdf exp(-exp(-z)) (note ev is
the minima form, the mirror image), gpcdf with k=0 is exponential
in the excess over theta, and the fits are checked against their
closed forms / score equations.
"""
import math
import unittest

import numpy as np
from scipy import special as sp

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def val(src, name="y"):
    return env(src)[name]


class TestRayleigh(unittest.TestCase):
    def test_pdf_cdf_hand(self):
        # b=2: pdf(2) = (2/4)*exp(-4/8) = 0.5*exp(-0.5)
        y = val("y = raylpdf(2, 2);")
        self.assertAlmostEqual(y[0, 0], 0.5 * math.exp(-0.5), places=14)
        y = val("y = raylcdf(2, 2);")
        self.assertAlmostEqual(y[0, 0], 1 - math.exp(-0.5), places=14)
        y = val("y = raylpdf([-1 0], 2);")
        self.assertEqual(y.ravel().tolist(), [0.0, 0.0])
        y = val("y = raylcdf(-1, 2);")
        self.assertEqual(y[0, 0], 0.0)

    def test_inv_roundtrip_and_ends(self):
        # median: b*sqrt(2 ln 2)
        y = val("y = raylinv(0.5, 2);")
        self.assertAlmostEqual(y[0, 0], 2 * math.sqrt(2 * math.log(2)),
                               places=13)
        y = val("y = raylcdf(raylinv(0.9, 3), 3);")
        self.assertAlmostEqual(y[0, 0], 0.9, places=13)
        y = val("y = raylinv([0 1], 2);")
        self.assertEqual(y[0, 0], 0.0)
        self.assertTrue(math.isinf(y[0, 1]))
        with self.assertRaises(EvalError):
            run_source("y = raylpdf(1, -2);")
        with self.assertRaises(EvalError):
            run_source("y = raylinv(1.5, 2);")

    def test_rnd_seeded_and_fit_closed_form(self):
        e = env("rng(42); a = raylrnd(2, 1, 5);"
                "rng(42); b = raylrnd(2, 1, 5);")
        self.assertTrue(np.array_equal(e["a"], e["b"]))
        self.assertTrue(np.all(e["a"] >= 0))
        # x = [3 4]: bhat = sqrt((9+16)/(2*2)) = 2.5 exactly
        e = env("[b, ci] = raylfit([3 4]);")
        self.assertAlmostEqual(e["b"][0, 0], 2.5, places=13)
        # exact pivot sum(x^2)/b^2 ~ chi2(2n)
        self.assertTrue(np.allclose(
            e["ci"].ravel(),
            [math.sqrt(25 / sp.chdtri(4, 0.025)),
             math.sqrt(25 / sp.chdtri(4, 0.975))]))
        # censored: total sum of squares over 2*uncensored
        e = env("b = raylfit([3 4], 0.05, [0 1]);")
        self.assertAlmostEqual(e["b"][0, 0], math.sqrt(25 / 2),
                               places=13)
        with self.assertRaises(EvalError):
            run_source("b = raylfit([1 -2]);")


class TestExtremeValue(unittest.TestCase):
    def test_ev_pdf_cdf_hand(self):
        # ev is the minima (Gumbel for minima) form:
        # pdf(mu) = 1/(sigma*e), cdf(mu) = 1-exp(-1)
        y = val("y = evpdf(1, 1, 2);")
        self.assertAlmostEqual(y[0, 0], 1 / (2 * math.e), places=14)
        y = val("y = evcdf(1, 1, 2);")
        self.assertAlmostEqual(y[0, 0], 1 - math.exp(-1), places=14)
        # mirror of gev k=0: evcdf(mu+z) = 1 - gevcdf(mu-z,0,mu,sigma)
        e = env("a = evcdf(2.3, 1, 2); b = gevcdf(-0.3, 0, 1, 2);")
        self.assertAlmostEqual(e["a"][0, 0], 1 - e["b"][0, 0],
                               places=13)

    def test_ev_inv_rnd_fit(self):
        y = val("y = evinv(1 - exp(-1), 1, 2);")
        self.assertAlmostEqual(y[0, 0], 1.0, places=13)
        y = val("y = evcdf(evinv(0.9, 1, 2), 1, 2);")
        self.assertAlmostEqual(y[0, 0], 0.9, places=13)
        e = env("rng(7); a = evrnd(1, 2, 1, 4);"
                "rng(7); b = evrnd(1, 2, 1, 4);")
        self.assertTrue(np.array_equal(e["a"], e["b"]))
        # MLE score equations for ev: with z=(x-mu)/sigma,
        # mean(exp(z)) = 1 and sigma = sum(x*exp(z))/n - mean(x)
        x = np.array([0.2, 1.1, 0.7, 2.0, 0.4, 1.5, 0.9, 0.3])
        e = env("[p, ci] = evfit([0.2 1.1 0.7 2.0 0.4 1.5 0.9 0.3]);")
        mu, sg = e["p"].ravel()
        z = (x - mu) / sg
        self.assertAlmostEqual(np.mean(np.exp(z)), 1.0, places=6)
        self.assertAlmostEqual(
            sg, np.sum(x * np.exp(z)) / len(x) - np.mean(x),
            places=6)
        self.assertEqual(e["ci"].shape, (2, 2))
        self.assertTrue(np.all(e["ci"][0] <= e["p"].ravel()))
        self.assertTrue(np.all(e["ci"][1] >= e["p"].ravel()))


class TestGev(unittest.TestCase):
    def test_gev_k0_is_gumbel_maxima(self):
        # cdf(mu) = exp(-1), pdf(mu) = 1/(sigma*e)
        y = val("y = gevcdf(1, 0, 1, 2);")
        self.assertAlmostEqual(y[0, 0], math.exp(-1), places=14)
        y = val("y = gevpdf(1, 0, 1, 2);")
        self.assertAlmostEqual(y[0, 0], 1 / (2 * math.e), places=14)
        y = val("y = gevinv(exp(-1), 0, 1, 2);")
        self.assertAlmostEqual(y[0, 0], 1.0, places=13)

    def test_gev_shape_support_and_roundtrip(self):
        # k=0.5, mu=0, sigma=1: lower endpoint mu-sigma/k = -2
        y = val("y = gevcdf([-3 -2], 0.5, 0, 1);")
        self.assertEqual(y.ravel().tolist(), [0.0, 0.0])
        y = val("y = gevpdf(-3, 0.5, 0, 1);")
        self.assertEqual(y[0, 0], 0.0)
        # hand cdf at x=0: t=(1+0)^(-2)=1 -> exp(-1) for any k
        y = val("y = gevcdf(0, 0.5, 0, 1);")
        self.assertAlmostEqual(y[0, 0], math.exp(-1), places=14)
        # k=-0.5: upper endpoint mu-sigma/k = 2
        y = val("y = gevcdf([2 3], -0.5, 0, 1);")
        self.assertEqual(y.ravel().tolist(), [1.0, 1.0])
        y = val("y = gevcdf(gevinv(0.9, 0.3, 1, 2), 0.3, 1, 2);")
        self.assertAlmostEqual(y[0, 0], 0.9, places=13)
        y = val("y = gevinv([0 1], 0.5, 0, 1);")
        self.assertEqual(y[0, 0], -2.0)
        self.assertTrue(math.isinf(y[0, 1]) and y[0, 1] > 0)
        y = val("y = gevinv([0 1], -0.5, 0, 1);")
        self.assertTrue(math.isinf(y[0, 0]) and y[0, 0] < 0)
        self.assertEqual(y[0, 1], 2.0)

    def test_gev_rnd_seeded_in_support(self):
        e = env("rng(3); a = gevrnd(0.5, 0, 1, 1, 50);"
                "rng(3); b = gevrnd(0.5, 0, 1, 1, 50);")
        self.assertTrue(np.array_equal(e["a"], e["b"]))
        self.assertTrue(np.all(e["a"] > -2))
        with self.assertRaises(EvalError):
            run_source("y = gevpdf(0, 0.1, 0, -1);")


class TestGp(unittest.TestCase):
    def test_gp_k0_is_exponential_excess(self):
        # theta=1, sigma=2: cdf(3) = 1-exp(-(3-1)/2) = 1-exp(-1)
        y = val("y = gpcdf(3, 0, 2, 1);")
        self.assertAlmostEqual(y[0, 0], 1 - math.exp(-1), places=14)
        y = val("y = gppdf(1, 0, 2, 1);")
        self.assertAlmostEqual(y[0, 0], 0.5, places=14)
        y = val("y = gpcdf([0.5 1], 0, 2, 1);")
        self.assertEqual(y.ravel().tolist(), [0.0, 0.0])
        # theta defaults to 0
        y = val("y = gpcdf(2, 0, 2);")
        self.assertAlmostEqual(y[0, 0], 1 - math.exp(-1), places=14)

    def test_gp_shape_support_and_roundtrip(self):
        # k=0.5 sigma=1 theta=0, x=3: 1+kx=2.5, cdf=1-2.5^(-2)
        y = val("y = gpcdf(3, 0.5, 1, 0);")
        self.assertAlmostEqual(y[0, 0], 1 - 2.5 ** -2, places=14)
        # k=-0.5: upper endpoint theta-sigma/k = 2
        y = val("y = gpcdf([2 3], -0.5, 1, 0);")
        self.assertEqual(y.ravel().tolist(), [1.0, 1.0])
        y = val("y = gppdf(3, -0.5, 1, 0);")
        self.assertEqual(y[0, 0], 0.0)
        y = val("y = gpcdf(gpinv(0.9, 0.3, 2, 1), 0.3, 2, 1);")
        self.assertAlmostEqual(y[0, 0], 0.9, places=13)
        y = val("y = gpinv([0 1], -0.5, 1, 0);")
        self.assertEqual(y.ravel().tolist(), [0.0, 2.0])

    def test_gp_rnd_and_fit(self):
        e = env("rng(11); a = gprnd(0.2, 2, 1, 1, 40);"
                "rng(11); b = gprnd(0.2, 2, 1, 1, 40);")
        self.assertTrue(np.array_equal(e["a"], e["b"]))
        self.assertTrue(np.all(e["a"] >= 1))
        # exponential excesses (k=0 truth): fit recovers small k and
        # sigma near the mean excess; score check via loglik slope
        x = [1.2, 2.5, 1.1, 3.9, 1.8, 2.2, 5.1, 1.4, 2.9, 1.6,
             4.4, 2.0, 1.3, 3.3, 2.7, 1.9, 6.2, 2.4, 1.7, 3.0]
        src = "[p, ci] = gpfit([" + " ".join(map(str, x)) + "], 0.05, 1);"
        e = env(src)
        k, sg = e["p"].ravel()
        yv = np.array(x) - 1.0
        # profile score: d/dk nll = 0 at the MLE (numeric)
        def nll(kk, ss):
            return len(yv) * math.log(ss) + (1 + 1 / kk) * np.sum(
                np.log1p(kk * yv / ss)) if abs(kk) > 1e-9 else \
                len(yv) * math.log(ss) + np.sum(yv) / ss
        eps = 1e-6
        self.assertAlmostEqual(
            (nll(k + eps, sg) - nll(k - eps, sg)) / (2 * eps),
            0.0, delta=1e-3)
        self.assertEqual(e["ci"].shape, (2, 2))
        self.assertGreater(sg, 0)
        # theta defaults to min(x)
        e = env("p = gpfit([2 3 5 4 9 3.5]);")
        self.assertEqual(e["p"].shape, (1, 2))
        with self.assertRaises(EvalError):
            run_source("p = gpfit([1 2 3], 0.05, 5);")


if __name__ == "__main__":
    unittest.main()
