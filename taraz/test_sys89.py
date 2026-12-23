#!/usr/bin/env python3
"""Guard for Plan-2 step 89: system analysis leftovers.

esort, dsort, lsiminfo, covar, hinfnorm, l2gain, pade
and getDelayMargin were all undefined, so a real MATLAB
script sorting poles by stability, reading settling
characteristics off a response, computing the output
covariance under white noise, measuring the H-infinity
norm or L2 gain, replacing a delay by its Pade
approximation or asking the delay margin of a loop died
at the first call although pole, stepinfo, gram,
getPeakGain and allmargin existed.

Witnesses are hand-computed from the documented
definitions.  esort orders by descending real part and
dsort by descending magnitude.  lsiminfo on
y = [0 1.2 0.99 1] at t = 0:3 with yfinal = 1 settles
inside the 2% band at t = 2, peaks 1.2 at t = 1.
covar(ss(-1,1,1,0), 1): A P + P A' + B B' = 0 gives
P = 1/2 and output covariance 1/2; discrete
ss(0.5,1,1,0,1) gives P = 1/(1-0.25) = 4/3.
hinfnorm and l2gain of the resonant 1/(s^2+0.2s+1)
peak at w = sqrt(1-0.02) with gain
1/(0.2*sqrt(1-0.01)) = 5.0252 (step 84 witness).
pade(1,1) is (2-s)/(2+s) and pade(1,2) is
(s^2-6s+12)/(s^2+6s+12).  getDelayMargin of
1/(s(s+1)): gain crossover w = 0.78615, phase margin
51.83 degrees, delay margin 0.9046/0.78615 = 1.1507 s
(step 84 witness).
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestSort(unittest.TestCase):
    def test_esort(self):
        e = env("[s, ndx] = esort([-3, -1+2i, -1-2i, 0.5])")
        np.testing.assert_allclose(
            np.asarray(e["s"]).ravel(),
            [0.5, -1 + 2j, -1 - 2j, -3])
        np.testing.assert_allclose(
            arr(e, "ndx").ravel(), [4, 2, 3, 1])

    def test_dsort(self):
        e = env("[s, ndx] = dsort([0.5, -0.9, 0.3+0.4i])")
        np.testing.assert_allclose(
            np.asarray(e["s"]).ravel(),
            [-0.9, 0.5, 0.3 + 0.4j])
        np.testing.assert_allclose(
            arr(e, "ndx").ravel(), [2, 1, 3])

    def test_column_shape_kept(self):
        e = env("s = esort([-1; -3; -2])")
        self.assertEqual(np.asarray(e["s"]).shape, (3, 1))
        np.testing.assert_allclose(
            arr(e, "s").ravel(), [-1, -2, -3])


class TestLsiminfo(unittest.TestCase):
    def test_witness(self):
        e = env("s = lsiminfo([0; 1.2; 0.99; 1], "
                "[0; 1; 2; 3], 1); st = s.SettlingTime; "
                "mn = s.Min; mnt = s.MinTime; "
                "mx = s.Max; mxt = s.MaxTime")
        self.assertEqual(float(arr(e, "st")), 2.0)
        self.assertEqual(float(arr(e, "mn")), 0.0)
        self.assertEqual(float(arr(e, "mnt")), 0.0)
        self.assertAlmostEqual(float(arr(e, "mx")), 1.2)
        self.assertEqual(float(arr(e, "mxt")), 1.0)

    def test_never_settles_is_nan(self):
        e = env("s = lsiminfo([0; 0.5], [0; 1], 1); "
                "st = s.SettlingTime")
        self.assertTrue(math.isnan(float(arr(e, "st"))))

    def test_bad_lengths_rejected(self):
        with self.assertRaises(EvalError):
            env("s = lsiminfo([0; 1], [0; 1; 2], 1)")


class TestCovar(unittest.TestCase):
    def test_continuous(self):
        e = env("c = covar(ss(-1, 1, 1, 0), 1)")
        np.testing.assert_allclose(arr(e, "c"), [[0.5]],
                                   atol=1e-12)

    def test_discrete_and_scaling(self):
        e = env("c = covar(ss(0.5, 1, 1, 0, 1), 3)")
        np.testing.assert_allclose(arr(e, "c"), [[4.0]],
                                   atol=1e-12)

    def test_feedthrough(self):
        # P = 1/2, cov = C P C' + D W D' = 0.5 + 4
        e = env("c = covar(ss(-1, 1, 1, 2), 1)")
        np.testing.assert_allclose(arr(e, "c"), [[4.5]],
                                   atol=1e-12)

    def test_unstable_rejected(self):
        with self.assertRaises(EvalError):
            env("c = covar(ss(1, 1, 1, 0), 1)")


class TestNorms(unittest.TestCase):
    def test_hinfnorm_resonant(self):
        e = env("[g, f] = hinfnorm(tf(1, [1 0.2 1]))")
        self.assertAlmostEqual(
            float(arr(e, "g")),
            1.0 / (0.2 * math.sqrt(0.99)), places=4)
        self.assertAlmostEqual(
            float(arr(e, "f")), math.sqrt(0.98), places=4)

    def test_hinfnorm_first_order(self):
        e = env("[g, f] = hinfnorm(tf(2, [1 1]))")
        self.assertAlmostEqual(float(arr(e, "g")), 2.0,
                               places=6)
        self.assertAlmostEqual(float(arr(e, "f")), 0.0,
                               places=6)

    def test_hinfnorm_unstable_inf(self):
        e = env("g = hinfnorm(tf(1, [1 -1]))")
        self.assertTrue(math.isinf(float(arr(e, "g"))))

    def test_l2gain(self):
        e = env("g = l2gain(tf(1, [1 0.2 1]))")
        self.assertAlmostEqual(
            float(arr(e, "g")),
            1.0 / (0.2 * math.sqrt(0.99)), places=4)


class TestPade(unittest.TestCase):
    def test_order1(self):
        e = env("[num, den] = pade(1, 1)")
        np.testing.assert_allclose(arr(e, "num"),
                                   [[-1, 2]], atol=1e-12)
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 2]], atol=1e-12)

    def test_order2_scaled_delay(self):
        # T = 2: (s^2 - 6s + 12) with s -> 2s over
        # (s^2 + 6s + 12) with s -> 2s, normalised:
        # num = [1 -3 3], den = [1 3 3]
        e = env("[num, den] = pade(2, 2)")
        np.testing.assert_allclose(arr(e, "num"),
                                   [[1, -3, 3]], atol=1e-12)
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 3, 3]], atol=1e-12)

    def test_single_output_is_system(self):
        e = env("sys = pade(1, 1); p = pole(sys); "
                "dc = dcgain(sys)")
        np.testing.assert_allclose(arr(e, "p"), [[-2]],
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "dc"), [[1]],
                                   atol=1e-12)

    def test_bad_order_rejected(self):
        with self.assertRaises(EvalError):
            env("[num, den] = pade(1, 0)")


class TestDelayMargin(unittest.TestCase):
    def test_witness(self):
        e = env("[dm, w] = getDelayMargin(tf(1, [1 1 0]))")
        self.assertAlmostEqual(float(arr(e, "dm")),
                               1.1507, places=3)
        self.assertAlmostEqual(float(arr(e, "w")),
                               0.78615, places=4)

    def test_no_crossover_inf(self):
        e = env("[dm, w] = getDelayMargin(tf(0.5, [1 1]))")
        self.assertTrue(math.isinf(float(arr(e, "dm"))))
        self.assertTrue(math.isnan(float(arr(e, "w"))))

    def test_negative_margin(self):
        # L = 10/(s+1)^3: |L| = 1 at (1+w^2)^1.5 = 10,
        # phase = -3 atan(w) below -180, margin negative
        w = math.sqrt(10 ** (2 / 3) - 1)
        pm = math.pi - 3 * math.atan(w)
        e = env("[dm, wc] = getDelayMargin("
                "tf(10, [1 3 3 1]))")
        self.assertAlmostEqual(float(arr(e, "wc")), w,
                               places=4)
        self.assertAlmostEqual(float(arr(e, "dm")),
                               pm / w, places=4)


if __name__ == "__main__":
    unittest.main()
