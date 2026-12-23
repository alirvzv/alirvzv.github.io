#!/usr/bin/env python3
"""Guard for Plan-2 step 55: documented hypothesis tests.

Differential probing against MathWorks' documented forms found
vartest/vartest2/vartestn (variance), signtest/runstest
(nonparametric location/randomness), lillietest (normality with
estimated parameters), friedman (blocked ranks) and fishertest
(2x2 exact) undefined -- eight functions -- so a real MATLAB
quality/DOE script testing whether a process variance changed,
whether runs look random, or whether blocked treatments differ
died at the first call.  Witnesses are hand-computed: chi-square
with df=4 has cdf 1-3*exp(-2) at 4, the F(4,2) cdf at 2.5 is
(5/6)^2, signtest counts are binomial over 16, the alternating
runs sequence has z = 2/sqrt(1.2), perfect Friedman concordance
gives Q=8 on df=2 (p = exp(-4)), and Fisher's tea table
[3 1; 1 3] has two-sided p = 34/70.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def val(src, name="y"):
    return env(src)[name][0, 0]


class TestVarTest(unittest.TestCase):
    def test_hand_values(self):
        # x=1:5 var=2.5 df=4; testing v=2.5 -> chisqstat=4,
        # cdf_chi2(4;4)=1-3e^-2=0.593994, both p=0.812012
        e = env("[h, p, ci, st] = vartest(1:5, 2.5);")
        self.assertFalse(bool(e["h"][0, 0]))
        self.assertAlmostEqual(e["p"][0, 0],
                               2 * 3 * math.exp(-2), places=12)
        st = e["st"].data[0][0]
        self.assertAlmostEqual(st["chisqstat"][0, 0], 4.0)
        self.assertEqual(st["df"][0, 0], 4.0)
        # ci = [10/chi2inv(.975,4), 10/chi2inv(.025,4)]
        #    = [10/11.1433, 10/0.48442]
        self.assertAlmostEqual(e["ci"][0, 0], 10 / 11.143287,
                               delta=1e-5)
        self.assertAlmostEqual(e["ci"][1, 0], 10 / 0.484419,
                               delta=1e-4)
        # tail right: p = 1-cdf = 3e^-2, ci upper inf
        e = env("[h, p, ci] = vartest(1:5, 2.5, 'Tail', 'right');")
        self.assertAlmostEqual(e["p"][0, 0], 3 * math.exp(-2),
                               places=12)
        self.assertTrue(math.isinf(e["ci"][1, 0]))
        # variance far above the null rejects
        self.assertTrue(bool(val(
            "y = vartest([0 10 0 10 0 10 0 10], 1);")))
        with self.assertRaises(EvalError):
            run_source("y = vartest(1:5, -1);")
        with self.assertRaises(EvalError):
            run_source("y = vartest(5, 1);")

    def test_matrix_columns(self):
        e = env("[h, p] = vartest([1 1; 2 2; 3 3; 4 4; 5 5], 2.5);")
        self.assertEqual(e["p"].shape, (1, 2))
        self.assertAlmostEqual(e["p"][0, 0], e["p"][0, 1])


class TestVarTest2(unittest.TestCase):
    def test_hand_values(self):
        # var([-2..2])=2.5 df4, var([-1 0 1])=1 df2, F=2.5
        # cdf_F(2.5;4,2) = ((4*2.5)/(4*2.5+2))^2 = (5/6)^2
        e = env("[h, p, ci, st] = vartest2([-2 -1 0 1 2],"
                " [-1 0 1]);")
        st = e["st"].data[0][0]
        self.assertAlmostEqual(st["fstat"][0, 0], 2.5)
        self.assertEqual(st["df1"][0, 0], 4.0)
        self.assertEqual(st["df2"][0, 0], 2.0)
        self.assertAlmostEqual(e["p"][0, 0],
                               2 * (1 - 25 / 36), places=12)
        self.assertLess(e["ci"][0, 0], 2.5)
        self.assertGreater(e["ci"][1, 0], 2.5)
        e = env("[h, p] = vartest2([-2 -1 0 1 2], [-1 0 1],"
                " 'Tail', 'right');")
        self.assertAlmostEqual(e["p"][0, 0], 11 / 36, places=12)
        # equal variances: F=1, df equal -> p=1
        self.assertAlmostEqual(
            val("[h, y] = vartest2(1:5, 2:6);"), 1.0, places=12)


class TestVarTestN(unittest.TestCase):
    def test_identical_spread_p_one(self):
        e = env("[p, st] = vartestn([1 2 3 10 11 12],"
                " [1 1 1 2 2 2], 'Display', 'off');")
        self.assertAlmostEqual(e["p"][0, 0], 1.0, places=12)
        st = e["st"].data[0][0]
        self.assertAlmostEqual(st["fstat"][0, 0], 0.0, places=12)
        self.assertEqual(st["df1"][0, 0], 1.0)
        self.assertEqual(st["df2"][0, 0], 4.0)
        # matrix form: columns are groups
        self.assertAlmostEqual(
            val("y = vartestn([1 10; 2 11; 3 12]);"), 1.0,
            places=12)

    def test_levene_hand_f(self):
        # z=|x-mean|: [1 0 1] vs [5 0 5]; SSB=32/3, SSW=52/3,
        # F=(32/3)/((52/3)/4)=32/13
        e = env("[p, st] = vartestn([4 5 6 0 5 10],"
                " [1 1 1 2 2 2], 'Display', 'off');")
        st = e["st"].data[0][0]
        self.assertAlmostEqual(st["fstat"][0, 0], 32 / 13,
                               places=12)
        self.assertGreater(e["p"][0, 0], 0.1)
        self.assertLess(e["p"][0, 0], 0.3)
        # Brown-Forsythe (median) same here by symmetry
        e2 = env("[p, st] = vartestn([4 5 6 0 5 10],"
                 " [1 1 1 2 2 2], 'TestType', 'BrownForsythe',"
                 " 'Display', 'off');")
        self.assertAlmostEqual(
            e2["st"].data[0][0]["fstat"][0, 0], 32 / 13,
            places=12)
        with self.assertRaises(EvalError):
            run_source("y = vartestn([1 2 3], [1 1 2]);")
        with self.assertRaises(EvalError):
            run_source("y = vartestn([1 2 3 4], [1 1 2 2],"
                       " 'TestType', 'nope');")


class TestSignTest(unittest.TestCase):
    def test_hand_values(self):
        # diffs vs 0: three positive, one negative; n=4, sign=3
        # both p = 2*P(Bin(4,.5)>=3) = 2*5/16
        e = env("[p, h, st] = signtest([1 2 3 -1]);")
        self.assertAlmostEqual(e["p"][0, 0], 10 / 16, places=12)
        self.assertFalse(bool(e["h"][0, 0]))
        st = e["st"].data[0][0]
        self.assertEqual(st["sign"][0, 0], 3.0)
        self.assertEqual(st["n"][0, 0], 4.0)
        e = env("[p, h] = signtest([1 2 3 -1], 0,"
                " 'Tail', 'right');")
        self.assertAlmostEqual(e["p"][0, 0], 5 / 16, places=12)
        # paired form and zeros dropped
        e = env("[p, h, st] = signtest([5 5 5 5], [1 1 1 9]);")
        self.assertEqual(e["st"].data[0][0]["sign"][0, 0], 3.0)
        e = env("[p, h, st] = signtest([0 1 2 3 -1]);")
        self.assertEqual(e["st"].data[0][0]["n"][0, 0], 4.0)
        # all ten above: p = 2/1024 rejects
        e = env("[p, h] = signtest(1:10);")
        self.assertAlmostEqual(e["p"][0, 0], 2 / 1024, places=12)
        self.assertTrue(bool(e["h"][0, 0]))


class TestRunsTest(unittest.TestCase):
    def test_hand_values(self):
        # alternating about median 5.5: R=6, n1=n2=3, mu=4,
        # var=1.2, z=2/sqrt(1.2)
        e = env("[h, p, st] = runstest([1 10 2 9 3 8]);")
        st = e["st"].data[0][0]
        self.assertEqual(st["nruns"][0, 0], 6.0)
        self.assertEqual(st["n1"][0, 0], 3.0)
        self.assertEqual(st["n2"][0, 0], 3.0)
        self.assertAlmostEqual(st["z"][0, 0], 2 / math.sqrt(1.2),
                               places=12)
        self.assertAlmostEqual(e["p"][0, 0], 0.0679, delta=1e-3)
        # clustered: R=2, z negated, same two-sided p
        e2 = env("[h, p, st] = runstest([1 2 3 8 9 10]);")
        self.assertEqual(e2["st"].data[0][0]["nruns"][0, 0], 2.0)
        self.assertAlmostEqual(e2["p"][0, 0], e["p"][0, 0],
                               places=12)
        # explicit centre value; equal values dropped
        e3 = env("[h, p, st] = runstest([1 10 5 2 9], 5);")
        self.assertEqual(e3["st"].data[0][0]["nruns"][0, 0], 4.0)


class TestLillieTest(unittest.TestCase):
    def test_hand_statistic(self):
        # x symmetric, mean 0, sd sqrt(5/3); D = 0.5-Phi(-0.3873)
        e = env("[h, p, k, c] = lillietest([-1.5 -0.5 0.5 1.5]);")
        self.assertFalse(bool(e["h"][0, 0]))
        self.assertAlmostEqual(e["k"][0, 0], 0.1507, delta=1e-3)
        # Lilliefors critval alpha=.05, n=4 is 0.381 (table)
        self.assertAlmostEqual(e["c"][0, 0], 0.381, delta=1e-9)
        self.assertGreater(e["p"][0, 0], 0.2)

    def test_skewed_rejects_and_logn(self):
        e = env("rng(4); x = exprnd(1, 1, 200);"
                "[h, p, k, c] = lillietest(x);")
        self.assertTrue(bool(e["h"][0, 0]))
        self.assertLess(e["p"][0, 0], 0.05)
        # log of lognormal data is normal: same D as lillietest
        # on the logs
        e = env("rng(4); x = lognrnd(0, 0.5, 1, 100);"
                "[h1, p1, k1] = lillietest(x, 'Distribution',"
                " 'logn'); [h2, p2, k2] = lillietest(log(x));")
        self.assertAlmostEqual(e["k1"][0, 0], e["k2"][0, 0],
                               places=12)
        with self.assertRaises(EvalError):
            run_source("y = lillietest([1 2 3]);")
        with self.assertRaises(EvalError):
            run_source("y = lillietest(1:10, 'Distribution',"
                       " 'nope');")


class TestFriedman(unittest.TestCase):
    def test_perfect_concordance(self):
        e = env("[p, tbl, st] = friedman([1 2 3; 1 2 3;"
                " 1 2 3; 1 2 3], 1, 'off');")
        # Q=8, df=2, chi2 survival exp(-Q/2)
        self.assertAlmostEqual(e["p"][0, 0], math.exp(-4),
                               places=12)
        st = e["st"].data[0][0]
        self.assertTrue(np.allclose(st["meanranks"],
                                    [[1.0, 2.0, 3.0]]))
        self.assertEqual(st["n"][0, 0], 4.0)
        self.assertEqual(len(e["tbl"].data[0]), 6)

    def test_no_effect_and_ties(self):
        # rank sums equal -> Q=0 -> p=1
        e = env("p = friedman([1 2 3; 3 2 1], 1, 'off');")
        self.assertAlmostEqual(e["p"][0, 0], 1.0, places=12)
        # tied row ranks 1.5 1.5 3
        e = env("[p, tbl, st] = friedman([1 1 2; 1 1 2],"
                " 1, 'off');")
        st = e["st"].data[0][0]
        self.assertTrue(np.allclose(st["meanranks"],
                                    [[1.5, 1.5, 3.0]]))
        with self.assertRaises(EvalError):
            run_source("y = friedman([1 2; 3 4], 2, 'off');")


class TestFisherTest(unittest.TestCase):
    def test_tea_table(self):
        e = env("[h, p, st] = fishertest([3 1; 1 3]);")
        self.assertFalse(bool(e["h"][0, 0]))
        self.assertAlmostEqual(e["p"][0, 0], 34 / 70, places=12)
        st = e["st"].data[0][0]
        self.assertAlmostEqual(st["OddsRatio"][0, 0], 9.0)
        ci = st["ConfidenceInterval"]
        self.assertLess(ci[0, 0], 1.0)
        self.assertGreater(ci[0, 1], 9.0)
        e = env("[h, p] = fishertest([3 1; 1 3],"
                " 'Tail', 'right');")
        self.assertAlmostEqual(e["p"][0, 0], 17 / 70, places=12)
        e = env("[h, p] = fishertest([3 1; 1 3],"
                " 'Tail', 'left');")
        self.assertAlmostEqual(e["p"][0, 0], 69 / 70, places=12)

    def test_strong_association(self):
        e = env("[h, p, st] = fishertest([10 1; 1 10]);")
        self.assertTrue(bool(e["h"][0, 0]))
        self.assertLess(e["p"][0, 0], 0.001)
        st = e["st"].data[0][0]
        self.assertAlmostEqual(st["OddsRatio"][0, 0], 100.0)
        self.assertGreater(st["ConfidenceInterval"][0, 0], 1.0)
        with self.assertRaises(EvalError):
            run_source("y = fishertest([1 2 3; 4 5 6]);")
        with self.assertRaises(EvalError):
            run_source("y = fishertest([1.5 1; 1 3]);")


if __name__ == "__main__":
    unittest.main()
