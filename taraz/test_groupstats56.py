#!/usr/bin/env python3
"""Guard for Plan-2 step 56: documented group/descriptive tools.

Differential probing against MathWorks' documented forms found
ztest (known-sigma mean test), lbqtest (Ljung-Box residual
autocorrelation), tabulate, grp2idx, dummyvar, grpstats and ecdf
undefined -- seven functions -- so a real MATLAB quality/DOE
script summarising defect counts by shift, building dummy
variables for a regression, or checking residual autocorrelation
died at the first call.  Witnesses are hand-computed: ztest on
[1 2 3 4] against m=0, sigma=2 gives z = 2.5/(2/2) = 2.5;
lbqtest on the alternating series [1 -1 1 -1] has rho1 = -3/4, so
Q(1) = 4*6*(9/16)/3 = 4.5; tabulate/grpstats/dummyvar counts are
exact small integers; ecdf([1 2 2 4]) steps 0, 1/4, 3/4, 1.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def val(src, name="y"):
    return env(src)[name][0, 0]


class TestZTest(unittest.TestCase):
    def test_hand_values(self):
        # mean 2.5, se = 2/sqrt(4) = 1, z = 2.5
        e = env("[h, p, ci, z] = ztest([1 2 3 4], 0, 2);")
        self.assertTrue(bool(e["h"][0, 0]))
        self.assertAlmostEqual(e["z"][0, 0], 2.5, places=12)
        # p = 2*(1-Phi(2.5)) = 0.012419
        self.assertAlmostEqual(e["p"][0, 0], 0.0124193, delta=1e-6)
        # ci = 2.5 +- 1.959964
        self.assertAlmostEqual(e["ci"][0, 0], 2.5 - 1.959964,
                               delta=1e-6)
        self.assertAlmostEqual(e["ci"][1, 0], 2.5 + 1.959964,
                               delta=1e-6)
        e = env("[h, p, ci, z] = ztest([1 2 3 4], 2.5, 2,"
                " 'Tail', 'right');")
        self.assertAlmostEqual(e["p"][0, 0], 0.5, places=12)
        self.assertTrue(math.isinf(e["ci"][1, 0]))
        with self.assertRaises(EvalError):
            run_source("y = ztest([1 2 3], 0, 0);")
        with self.assertRaises(EvalError):
            run_source("y = ztest([1 2 3], 0);")

    def test_matrix_columns(self):
        e = env("[h, p, ci, z] = ztest([1 10; 2 10; 3 10; 4 10],"
                " 0, 2);")
        self.assertEqual(e["z"].shape, (1, 2))
        self.assertAlmostEqual(e["z"][0, 0], 2.5, places=12)
        self.assertAlmostEqual(e["z"][0, 1], 10.0, places=12)


class TestLbqTest(unittest.TestCase):
    def test_hand_q(self):
        # x = [1 -1 1 -1], mean 0, rho1 = -3/4
        # Q(1) = n(n+2) rho1^2/(n-1) = 24*(9/16)/3 = 4.5
        e = env("[h, p, q, c] = lbqtest([1 -1 1 -1],"
                " 'Lags', 1);")
        self.assertAlmostEqual(e["q"][0, 0], 4.5, places=12)
        # chi2 df=1 survival at 4.5 = 2*(1-Phi(sqrt(4.5)))
        self.assertAlmostEqual(e["p"][0, 0], 0.0338949, delta=1e-6)
        self.assertTrue(bool(e["h"][0, 0]))
        # critval chi2inv(0.95, 1) = 3.841459
        self.assertAlmostEqual(e["c"][0, 0], 3.841459, delta=1e-6)

    def test_lags_vector_and_dof(self):
        e = env("[h, p, q] = lbqtest([1 -1 1 -1 1 -1],"
                " 'Lags', [1 2]);")
        self.assertEqual(e["q"].shape, (1, 2))
        self.assertGreater(e["q"][0, 1], e["q"][0, 0])
        # DOF reduces the chi-square df, not Q
        e2 = env("[h, p, q, c] = lbqtest([1 -1 1 -1],"
                 " 'Lags', 2, 'DOF', 1);")
        e3 = env("[h, p, q, c] = lbqtest([1 -1 1 -1],"
                 " 'Lags', 2);")
        self.assertAlmostEqual(e2["q"][0, 0], e3["q"][0, 0],
                               places=12)
        self.assertLess(e2["c"][0, 0], e3["c"][0, 0])
        with self.assertRaises(EvalError):
            run_source("y = lbqtest([1 2 3], 'Lags', 3);")
        with self.assertRaises(EvalError):
            run_source("y = lbqtest([1 1 1 1]);")


class TestTabulate(unittest.TestCase):
    def test_numeric(self):
        e = env("t = tabulate([1 2 2 3 3 3]);")
        self.assertTrue(np.allclose(
            e["t"], [[1, 1, 100 / 6], [2, 2, 200 / 6],
                     [3, 3, 50.0]]))

    def test_text(self):
        e = env("t = tabulate({'b'; 'a'; 'b'});")
        rows = e["t"].data
        self.assertEqual([r[0] for r in rows], ["a", "b"])
        self.assertEqual(rows[0][1][0, 0], 1.0)
        self.assertEqual(rows[1][1][0, 0], 2.0)
        self.assertAlmostEqual(rows[1][2][0, 0], 200 / 3)


class TestGrp2Idx(unittest.TestCase):
    def test_numeric_and_text(self):
        e = env("[g, gn, gl] = grp2idx([10 20 10 30]);")
        self.assertTrue(np.allclose(e["g"].ravel(), [1, 2, 1, 3]))
        self.assertTrue(np.allclose(e["gl"].ravel(), [10, 20, 30]))
        self.assertEqual([r[0] for r in e["gn"].data],
                         ["10", "20", "30"])
        e = env("[g, gn] = grp2idx({'b'; 'a'; 'b'});")
        self.assertTrue(np.allclose(e["g"].ravel(), [2, 1, 2]))
        self.assertEqual([r[0] for r in e["gn"].data], ["a", "b"])
        # NaN is a missing group
        e = env("g = grp2idx([1 NaN 2]);")
        self.assertTrue(math.isnan(e["g"][1, 0]))


class TestDummyVar(unittest.TestCase):
    def test_vector_and_matrix(self):
        e = env("d = dummyvar([1 2 1 3]');")
        self.assertTrue(np.allclose(
            e["d"], [[1, 0, 0], [0, 1, 0], [1, 0, 0],
                     [0, 0, 1]]))
        # two grouping variables: blocks side by side
        e = env("d = dummyvar([1 1; 1 2; 2 1]);")
        self.assertTrue(np.allclose(
            e["d"], [[1, 0, 1, 0], [1, 0, 0, 1],
                     [0, 1, 1, 0]]))
        e = env("d = dummyvar({'a'; 'b'; 'a'});")
        self.assertTrue(np.allclose(
            e["d"], [[1, 0], [0, 1], [1, 0]]))


class TestGrpStats(unittest.TestCase):
    def test_mean_and_stats(self):
        # group 1: [1 3] mean 2; group 2: [10 20 30] mean 20
        e = env("s = grpstats([1 10 3 20 30]', [1 2 1 2 2]');")
        self.assertTrue(np.allclose(e["s"].ravel(), [2.0, 20.0]))
        e = env("s = grpstats([1 10 3 20 30]', [1 2 1 2 2]',"
                " {'mean', 'numel', 'max'});")
        self.assertTrue(np.allclose(
            e["s"], [[2, 2, 3], [20, 3, 30]]))
        # std of [1 3] is sqrt(2); sem = std/sqrt(n) = 1
        e = env("s = grpstats([1 3]', [1 1]', {'std', 'sem'});")
        self.assertAlmostEqual(e["s"][0, 0], math.sqrt(2),
                               places=12)
        self.assertAlmostEqual(e["s"][0, 1], 1.0, places=12)

    def test_gname_and_handle_and_matrix(self):
        e = env("s = grpstats([1 10 3]', {'a'; 'b'; 'a'},"
                " {'gname', 'mean'});")
        rows = e["s"].data
        self.assertEqual([r[0] for r in rows], ["a", "b"])
        self.assertEqual(rows[0][1][0, 0], 2.0)
        e = env("s = grpstats([1 10 3]', [1 2 1]',"
                " @(x) sum(x));")
        self.assertTrue(np.allclose(e["s"].ravel(), [4.0, 10.0]))
        e = env("s = grpstats([1 100; 3 300; 10 1000],"
                " [1 1 2]', 'mean');")
        self.assertTrue(np.allclose(e["s"], [[2, 200],
                                             [10, 1000]]))
        with self.assertRaises(EvalError):
            run_source("s = grpstats([1 2]', [1 2 3]', 'mean');")
        with self.assertRaises(EvalError):
            run_source("s = grpstats([1 2]', [1 2]', 'nope');")


class TestEcdf(unittest.TestCase):
    def test_steps(self):
        e = env("[f, x] = ecdf([1 2 2 4]);")
        self.assertTrue(np.allclose(e["x"].ravel(), [1, 1, 2, 4]))
        self.assertTrue(np.allclose(
            e["f"].ravel(), [0, 0.25, 0.75, 1.0]))
        e = env("[f, x] = ecdf([1 2 2 4], 'Function',"
                " 'survivor');")
        self.assertTrue(np.allclose(
            e["f"].ravel(), [1.0, 0.75, 0.25, 0.0]))
        e = env("[f, x] = ecdf([1 2 2 4], 'Function',"
                " 'cumulative hazard');")
        self.assertAlmostEqual(e["f"][1, 0], -math.log(0.75),
                               places=12)

    def test_bounds_and_frequency(self):
        e = env("[f, x, flo, fup] = ecdf(1:20);")
        self.assertTrue(np.all(e["flo"] <= e["f"] + 1e-12))
        self.assertTrue(np.all(e["fup"] >= e["f"] - 1e-12))
        self.assertTrue(np.all(e["flo"] >= 0))
        self.assertTrue(np.all(e["fup"] <= 1))
        # frequency weights: value 1 twice, 2 once
        e = env("[f, x] = ecdf([1 2], 'Frequency', [2 1]);")
        self.assertTrue(np.allclose(
            e["f"].ravel(), [0, 2 / 3, 1.0]))
        with self.assertRaises(EvalError):
            run_source("[f, x] = ecdf([1 2], 'Function', 'nope');")


if __name__ == "__main__":
    unittest.main()
