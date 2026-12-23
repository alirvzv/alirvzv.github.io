#!/usr/bin/env python3
"""Guard for Plan-2 step 51: distribution fitting (*fit family + mle).

Differential probing against MathWorks' documented forms found
normfit, expfit, poissfit, unifit, gamfit, betafit, lognfit,
binofit and mle all undefined, so a real MATLAB script fitting a
distribution to failure times, demand counts or quality data --
the classic industrial-engineering input-modelling step -- died
at the first call even though fitdist existed.  Witnesses are
hand-computed from the documented definitions: normfit reports
the sample mean and the n-1 standard deviation with t and
chi-square intervals, expfit/poissfit use the exact chi-square
pivots, unifit reports min/max with the exact range pivot,
binofit is the Clopper-Pearson interval, gamfit/betafit/lognfit
are the MLEs (checked against fitdist and the score equations),
and mle fits a named distribution or a user pdf/nloglf from a
starting point.
"""
import math
import unittest

import numpy as np
from scipy import special as sp

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


class TestNormLogn(unittest.TestCase):
    def test_normfit_hand(self):
        # x = 1..5: mean 3, s = sqrt(10/4) = sqrt(2.5)
        e = env("[mu, sg, muci, sgci] = normfit([1 2 3 4 5]);")
        self.assertAlmostEqual(e["mu"][0, 0], 3.0, places=12)
        s = math.sqrt(2.5)
        self.assertAlmostEqual(e["sg"][0, 0], s, places=12)
        t = sp.stdtrit(4, 0.975)
        self.assertTrue(np.allclose(
            e["muci"].ravel(), [3 - t * s / math.sqrt(5),
                                3 + t * s / math.sqrt(5)]))
        self.assertTrue(np.allclose(
            e["sgci"].ravel(),
            [s * math.sqrt(4 / sp.chdtri(4, 0.025)),
             s * math.sqrt(4 / sp.chdtri(4, 0.975))]))
        # alpha narrows/widens: 90% interval inside 95%
        e = env("[~, ~, a] = normfit([1 2 3 4 5], 0.10);"
                "[~, ~, b] = normfit([1 2 3 4 5]);")
        self.assertLess(e["a"][1, 0] - e["a"][0, 0],
                        e["b"][1, 0] - e["b"][0, 0])

    def test_normfit_freq_and_censoring(self):
        # freq: [1 3] with freq [3 1] is [1 1 1 3], mean 1.5
        e = env("mu = normfit([1 3], 0.05, [0 0], [3 1]);")
        self.assertAlmostEqual(e["mu"][0, 0], 1.5, places=12)
        # censored normal MLE: score equations hold; censoring the
        # largest point pushes mu above the uncensored mean
        e = env("[mu, sg] = normfit([1 2 3 4 5], 0.05,"
                " [0 0 0 0 1]);")
        self.assertGreater(e["mu"][0, 0], 3.0)
        self.assertGreater(e["sg"][0, 0], 0.0)

    def test_lognfit_is_normfit_on_logs(self):
        e = env("[mu, sg] = lognfit(exp([0 1 2]));")
        self.assertAlmostEqual(e["mu"][0, 0], 1.0, places=12)
        self.assertAlmostEqual(e["sg"][0, 0], 1.0, places=12)
        with self.assertRaises(EvalError):
            run_source("x = lognfit([1 -2 3]);")


class TestExactPivots(unittest.TestCase):
    def test_expfit(self):
        # mean of [1 2 3 4] = 2.5; CI 2n*mu/chi2(2n)
        e = env("[mu, ci] = expfit([1 2 3 4]);")
        self.assertAlmostEqual(e["mu"][0, 0], 2.5, places=12)
        self.assertTrue(np.allclose(
            e["ci"].ravel(),
            [20 / sp.chdtri(8, 0.025), 20 / sp.chdtri(8, 0.975)]))
        # censored: total time 10 over 3 failures
        e = env("mu = expfit([1 2 3 4], 0.05, [0 0 0 1]);")
        self.assertAlmostEqual(e["mu"][0, 0], 10 / 3, places=12)
        with self.assertRaises(EvalError):
            run_source("x = expfit([1 -2]);")

    def test_poissfit(self):
        # counts sum 10 over n=4, lambda 2.5
        e = env("[lam, ci] = poissfit([1 2 3 4]);")
        self.assertAlmostEqual(e["lam"][0, 0], 2.5, places=12)
        self.assertTrue(np.allclose(
            e["ci"].ravel(),
            [sp.chdtri(20, 0.975) / 8, sp.chdtri(22, 0.025) / 8]))
        e = env("[lam, ci] = poissfit([0 0 0]);")
        self.assertEqual(e["lam"][0, 0], 0.0)
        self.assertEqual(e["ci"][0, 0], 0.0)
        self.assertGreater(e["ci"][1, 0], 0.0)
        with self.assertRaises(EvalError):
            run_source("x = poissfit([1.5 2]);")

    def test_unifit(self):
        e = env("[a, b, aci, bci] = unifit([2 5 3 9 4]);")
        self.assertEqual(e["a"][0, 0], 2.0)
        self.assertEqual(e["b"][0, 0], 9.0)
        # exact pivot T=(min-a)/(max-min), P(T>t)=(1+t)^-(n-1)
        t = 0.025 ** (-1 / 4) - 1
        self.assertTrue(np.allclose(e["aci"].ravel(),
                                    [2 - 7 * t, 2.0]))
        self.assertTrue(np.allclose(e["bci"].ravel(),
                                    [9.0, 9 + 7 * t]))

    def test_binofit_clopper_pearson(self):
        e = env("[p, ci] = binofit(3, 10);")
        self.assertAlmostEqual(e["p"][0, 0], 0.3, places=12)
        self.assertTrue(np.allclose(
            e["ci"].ravel(),
            [sp.betaincinv(3, 8, 0.025),
             sp.betaincinv(4, 7, 0.975)]))
        e = env("[p, ci] = binofit(0, 10);")
        self.assertEqual(e["ci"][0, 0], 0.0)
        e = env("[p, ci] = binofit(10, 10);")
        self.assertEqual(e["ci"][0, 1], 1.0)
        with self.assertRaises(EvalError):
            run_source("x = binofit(11, 10);")


class TestGamBeta(unittest.TestCase):
    def test_gamfit_matches_fitdist_and_score(self):
        x = [0.5, 1.2, 2.0, 3.1, 0.8, 1.7, 2.4, 0.3]
        e = env(f"[parm, ci] = gamfit([{ ' '.join(map(str, x))}]);"
                f"pd = fitdist([{ ' '.join(map(str, x))}], 'Gamma');")
        self.assertTrue(np.allclose(
            e["parm"].ravel(), e["pd"].data[0][0]
            ["ParameterValues"].ravel(), atol=1e-8))
        a, b = e["parm"].ravel()
        # score: log(a)-psi(a) = log(mean)-mean(log x); a*b = mean
        self.assertAlmostEqual(a * b, np.mean(x), places=10)
        self.assertAlmostEqual(
            math.log(a) - sp.digamma(a),
            math.log(np.mean(x)) - np.mean(np.log(x)), places=10)
        self.assertEqual(e["ci"].shape, (2, 2))
        self.assertTrue(np.all(e["ci"][0] < e["parm"].ravel()))
        self.assertTrue(np.all(e["ci"][1] > e["parm"].ravel()))

    def test_betafit_matches_fitdist_and_score(self):
        x = [0.2, 0.5, 0.7, 0.4, 0.9, 0.3, 0.6]
        src = " ".join(map(str, x))
        e = env(f"[parm, ci] = betafit([{src}]);"
                f"pd = fitdist([{src}], 'Beta');")
        self.assertTrue(np.allclose(
            e["parm"].ravel(), e["pd"].data[0][0]
            ["ParameterValues"].ravel(), atol=1e-8))
        a, b = e["parm"].ravel()
        self.assertAlmostEqual(
            sp.digamma(a) - sp.digamma(a + b),
            np.mean(np.log(x)), places=9)
        self.assertTrue(np.all(e["ci"][0] < e["parm"].ravel()))
        with self.assertRaises(EvalError):
            run_source("x = betafit([0.5 1.2]);")


class TestMle(unittest.TestCase):
    def test_named_distributions(self):
        # normal MLE sigma divides by n (unlike normfit's n-1)
        e = env("[p, ci] = mle([1 2 3 4 5], 'distribution',"
                " 'normal');")
        self.assertTrue(np.allclose(e["p"].ravel(),
                                    [3.0, math.sqrt(2.0)]))
        self.assertEqual(e["ci"].shape, (2, 2))
        self.assertTrue(np.all(e["ci"][0] < e["p"].ravel()))
        self.assertTrue(np.all(e["ci"][1] > e["p"].ravel()))
        e = env("p = mle([1 2 3 4], 'distribution',"
                " 'exponential');")
        self.assertAlmostEqual(e["p"][0, 0], 2.5, places=12)
        e = env("p = mle([2 5 3 9], 'distribution', 'uniform');")
        self.assertTrue(np.allclose(e["p"].ravel(), [2.0, 9.0]))
        with self.assertRaises(EvalError):
            run_source("p = mle([1 2], 'distribution', 'nope');")

    def test_custom_pdf_and_nloglf(self):
        # Rayleigh pdf with sigma: MLE sigma = sqrt(mean(x.^2)/2)
        e = env("x = [1 2 3];"
                "p = mle(x, 'pdf', @(x, s) (x./s.^2).*exp("
                "-x.^2./(2*s.^2)), 'start', 1);")
        self.assertAlmostEqual(e["p"][0, 0],
                               math.sqrt(14 / 6), places=6)
        # nloglf(params, data): normal mu with sigma fixed at 1
        e = env("[p, ci] = mle([1 2 3 4 5], 'nloglf',"
                " @(th, x) sum((x - th(1)).^2)/2, 'start', 0);")
        self.assertAlmostEqual(e["p"][0, 0], 3.0, places=6)
        # se = 1/sqrt(5), 95% CI half-width 1.96/sqrt(5)
        self.assertAlmostEqual(e["ci"][1, 0] - 3.0,
                               1.959964 / math.sqrt(5), places=4)
        with self.assertRaises(EvalError):
            run_source("p = mle([1 2 3], 'pdf', @(x, s) x);")


if __name__ == "__main__":
    unittest.main()
