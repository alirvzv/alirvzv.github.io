#!/usr/bin/env python3
"""Guard for Plan-2 step 57: resampling/multivariate tools.

bootci, jackknife, mahal, manova1, kmedoids, cmdscale,
procrustes and clusterdata were undefined, so a real MATLAB
script bootstrapping a mean, jackknifing, screening outliers by
Mahalanobis distance, testing group means multivariately,
clustering around medoids, embedding distances, aligning shapes
or cutting a linkage tree died at the first call.  Witnesses are
hand-computed: jackknife means of [1 2 3 4] leave-one-out are
3, 8/3, 7/3, 2; mahal against the four corners of a 2x2 square
(cov = (4/3)I) gives 3 at [3 1] and 0 at the centre; cmdscale of
a unit square's distances reconstructs pairwise distances 1 and
sqrt(2); procrustes of a rotated/scaled/translated copy has
d = 0; identical groups give manova1 p = 1.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


class TestBootci(unittest.TestCase):
    def test_constant_and_seeded(self):
        e = env("rng(7); ci = bootci(200, @mean, [5 5 5 5]');")
        self.assertEqual(e["ci"].shape, (2, 1))
        self.assertAlmostEqual(e["ci"][0, 0], 5.0, places=12)
        self.assertAlmostEqual(e["ci"][1, 0], 5.0, places=12)
        a = env("rng(3); ci = bootci(500, {@mean, (1:20)'},"
                " 'type', 'per');")["ci"]
        b = env("rng(3); ci = bootci(500, {@mean, (1:20)'},"
                " 'type', 'per');")["ci"]
        self.assertTrue(np.array_equal(a, b))
        # bootstrap means of 1..20 stay inside [1, 20] and the
        # interval brackets the sample mean 10.5
        self.assertLess(a[0, 0], 10.5)
        self.assertGreater(a[1, 0], 10.5)
        self.assertGreaterEqual(a[0, 0], 1.0)
        self.assertLessEqual(a[1, 0], 20.0)

    def test_alpha_and_errors(self):
        e = env("rng(3); ci = bootci(500, @mean, (1:20)',"
                " 'alpha', 0.5, 'type', 'cper');")
        self.assertLess(e["ci"][1, 0] - e["ci"][0, 0], 6.0)
        with self.assertRaises(EvalError):
            run_source("ci = bootci(0, @mean, [1 2 3]');")
        with self.assertRaises(EvalError):
            run_source("ci = bootci(100, @mean, [1 2 3]',"
                       " 'type', 'bogus');")


class TestJackknife(unittest.TestCase):
    def test_hand_means(self):
        e = env("j = jackknife(@mean, [1 2 3 4]');")
        self.assertEqual(e["j"].shape, (4, 1))
        for got, want in zip(e["j"].ravel(),
                             [3.0, 8 / 3, 7 / 3, 2.0]):
            self.assertAlmostEqual(got, want, places=12)

    def test_two_datasets(self):
        # corr of paired columns, leave-one-out rows stay paired
        e = env("j = jackknife(@(x, y) mean(x - y),"
                " [1 2 3]', [1 1 1]');")
        for got, want in zip(e["j"].ravel(), [1.5, 1.0, 0.5]):
            self.assertAlmostEqual(got, want, places=12)
        with self.assertRaises(EvalError):
            run_source("j = jackknife(@mean, [1]', [1 2]');")


class TestMahal(unittest.TestCase):
    def test_square_corners(self):
        e = env("X = [0 0; 2 0; 0 2; 2 2];"
                " d = mahal([1 1; 3 1; 1 3], X);")
        # cov(X) = (4/3) I, centre (1,1): d = |y-c|^2 * 3/4
        self.assertAlmostEqual(e["d"][0, 0], 0.0, places=12)
        self.assertAlmostEqual(e["d"][1, 0], 3.0, places=12)
        self.assertAlmostEqual(e["d"][2, 0], 3.0, places=12)

    def test_errors(self):
        with self.assertRaises(EvalError):
            run_source("d = mahal([1 2], [1 2 3; 4 5 6]);")
        with self.assertRaises(EvalError):
            run_source("d = mahal([1 1], [0 0; 1 1; 2 2]);")


class TestManova1(unittest.TestCase):
    def test_identical_and_separated(self):
        e = env("X = [0 0; 1 0; 0 1; 1 1; 0 0; 1 0; 0 1; 1 1];"
                " g = [1 1 1 1 2 2 2 2]';"
                " [d, p, stats] = manova1(X, g);")
        self.assertAlmostEqual(e["p"][0, 0], 1.0, places=9)
        self.assertEqual(e["d"][0, 0], 0.0)
        e = env("X = [0 0; 1 0; 0 1; 1 1;"
                " 10 10; 11 10; 10 11; 11 11];"
                " g = [1 1 1 1 2 2 2 2]';"
                " [d, p, stats] = manova1(X, g);")
        self.assertLess(e["p"][0, 0], 0.01)
        self.assertGreaterEqual(e["d"][0, 0], 1.0)
        # one nonzero eigenvalue: groups differ along (1,1)
        ev = e["stats"].data[0][0]["eigenval"].ravel()
        self.assertGreater(ev[0], 10.0)
        self.assertAlmostEqual(ev[1], 0.0, delta=1e-8)


class TestKmedoids(unittest.TestCase):
    def test_two_clusters(self):
        e = env("X = [0; 1; 2; 100; 101; 102];"
                " [idx, C, sumd, D, midx] = kmedoids(X, 2);")
        idx = e["idx"].ravel()
        self.assertEqual(idx[0], idx[1])
        self.assertEqual(idx[1], idx[2])
        self.assertEqual(idx[3], idx[4])
        self.assertNotEqual(idx[0], idx[3])
        # medoids are actual data points: 1 and 101 (centres)
        self.assertEqual(sorted(e["C"].ravel().tolist()),
                         [1.0, 101.0])
        self.assertEqual(sorted(e["midx"].ravel().tolist()),
                         [2.0, 5.0])
        self.assertAlmostEqual(float(np.sum(e["sumd"])), 4.0,
                               places=12)
        self.assertEqual(e["D"].shape, (6, 2))

    def test_cityblock_and_errors(self):
        e = env("X = [0 0; 0 1; 10 10; 10 11];"
                " [idx, C] = kmedoids(X, 2,"
                " 'Distance', 'cityblock');")
        self.assertEqual(e["idx"][0, 0], e["idx"][1, 0])
        self.assertNotEqual(e["idx"][0, 0], e["idx"][2, 0])
        with self.assertRaises(EvalError):
            run_source("[idx, C] = kmedoids([1; 2], 3);")


class TestCmdscale(unittest.TestCase):
    def test_unit_square(self):
        e = env("X = [0 0; 1 0; 1 1; 0 1];"
                " [Y, ev] = cmdscale(pdist(X));")
        Y = e["Y"]
        # first two coordinates reconstruct the square distances
        for i in range(4):
            for j in range(4):
                want = math.hypot(*(np.array(
                    [[0, 0], [1, 0], [1, 1], [0, 1]])[i]
                    - np.array([[0, 0], [1, 0], [1, 1],
                                [0, 1]])[j]))
                got = math.hypot(*(Y[i, :2] - Y[j, :2]))
                self.assertAlmostEqual(got, want, delta=1e-9)
        ev = e["ev"].ravel()
        self.assertAlmostEqual(ev[0], 1.0, delta=1e-9)
        self.assertAlmostEqual(ev[1], 1.0, delta=1e-9)
        self.assertAlmostEqual(ev[2], 0.0, delta=1e-9)

    def test_matrix_form_and_errors(self):
        e = env("D = [0 3 4; 3 0 5; 4 5 0]; Y = cmdscale(D);")
        Y = e["Y"]
        self.assertAlmostEqual(math.hypot(*(Y[0, :2] - Y[1, :2])),
                               3.0, delta=1e-9)
        self.assertAlmostEqual(math.hypot(*(Y[1, :2] - Y[2, :2])),
                               5.0, delta=1e-9)
        with self.assertRaises(EvalError):
            run_source("Y = cmdscale([0 1; 2 0]);")


class TestProcrustes(unittest.TestCase):
    def test_similarity_copy(self):
        # Y = 2 * X rotated 90 deg + [5 -3]; aligning Y to X is exact
        e = env("X = [0 0; 1 0; 0 2; 1 2];"
                " Y = [5 -3; 5 -1; 1 -3; 1 -1];"
                " [d, Z, tr] = procrustes(X, Y);")
        self.assertAlmostEqual(e["d"][0, 0], 0.0, delta=1e-12)
        self.assertTrue(np.allclose(e["Z"], e["X"], atol=1e-9))
        tr = e["tr"].data[0][0]
        self.assertAlmostEqual(tr["b"][0, 0], 0.5, delta=1e-9)

    def test_reflection_and_errors(self):
        e = env("X = [0 0; 1 0; 0 2]; Y = [0 0; -1 0; 0 2];"
                " [d, Z] = procrustes(X, Y);")
        self.assertAlmostEqual(e["d"][0, 0], 0.0, delta=1e-12)
        with self.assertRaises(EvalError):
            run_source("[d, Z] = procrustes([0 0; 1 0],"
                       " [0 0; 1 0; 2 0]);")


class TestClusterdata(unittest.TestCase):
    def test_maxclust_and_cutoff(self):
        e = env("X = [0; 1; 2; 100; 101; 102];"
                " T = clusterdata(X, 'maxclust', 2);")
        T = e["T"].ravel()
        self.assertEqual(T[0], T[2])
        self.assertEqual(T[3], T[5])
        self.assertNotEqual(T[0], T[3])
        e = env("X = [0; 1; 2; 100; 101; 102];"
                " T = clusterdata(X, 1.5);")
        self.assertEqual(len(set(e["T"].ravel().tolist())), 2)
        e = env("X = [0; 1; 2; 100; 101; 102];"
                " T = clusterdata(X, 'linkage', 'ward',"
                " 'maxclust', 2);")
        self.assertEqual(len(set(e["T"].ravel().tolist())), 2)

    def test_errors(self):
        with self.assertRaises(EvalError):
            run_source("T = clusterdata([1; 2; 3], 'maxclust', 0);")
        with self.assertRaises(EvalError):
            run_source("T = clusterdata([1; 2; 3]);")


if __name__ == "__main__":
    unittest.main()
