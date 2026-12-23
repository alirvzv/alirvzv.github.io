#!/usr/bin/env python3
"""Guard for Plan-2 step 99: theoretical BER (qfunc/berawgn/berfading).

qfunc, qfuncinv, berawgn, berfading and berconfint were all
undefined, so a documented MathWorks BER-analysis script died at
the first call even though pskmod/qammod/awgn/biterr and the
coding/interleaving families arrived in steps 92-96.

Witnesses are hand-known values and identities, not the
implementation: Q(0) = 1/2, Q(1) = 0.15865525393145707,
Q(sqrt(2)) = 0.07864960352514257 (BPSK/QPSK BER at Eb/N0 = 0 dB),
qfuncinv(1/2) = 0 and qfuncinv(Q(2)) = 2; coherent BFSK at 0 dB
is Q(1), noncoherent BFSK is (1/2)exp(-1/2), binary DPSK is
(1/2)exp(-1), differentially encoded BPSK is 2p(1-p) with
p = Q(sqrt(2)), 16-QAM BER at 0 dB is (3/4)Q(sqrt(4/5)) and its
SER is 3Q - (9/4)Q^2 with the same Q, 4-PAM SER is
(3/2)Q(sqrt(4/5)); Rayleigh BPSK at 0 dB is
(1/2)(1 - 1/sqrt(2)), Rayleigh DPSK is 1/4, Rician K = 0 is
Rayleigh, and two-branch MRC BPSK follows the closed form with
mu = sqrt((g/2)/(1 + g/2)); berconfint(100, 10^6) is the exact
Clopper-Pearson interval [8.1365e-05, 1.2163e-04] around 1e-4.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


def scalar(e, name):
    return float(arr(e, name).ravel()[0])


Q1 = 0.15865525393145707
Q_SQRT2 = 0.07864960352514257


class TestQfunc(unittest.TestCase):
    def test_values(self):
        e = env("a = qfunc(0); b = qfunc(1); c = qfunc(-1); "
                "d = qfunc([0 1; 2 3]); f = qfunc(Inf); "
                "g = qfunc(-Inf)")
        self.assertAlmostEqual(scalar(e, "a"), 0.5, places=15)
        self.assertAlmostEqual(scalar(e, "b"), Q1, places=14)
        self.assertAlmostEqual(scalar(e, "c"), 1.0 - Q1, places=14)
        np.testing.assert_allclose(
            arr(e, "d"),
            [[0.5, Q1], [0.022750131948179195,
                         0.0013498980316300935]], rtol=1e-12)
        self.assertEqual(scalar(e, "f"), 0.0)
        self.assertEqual(scalar(e, "g"), 1.0)

    def test_inverse(self):
        e = env("a = qfuncinv(0.5); b = qfuncinv(qfunc(2)); "
                "c = qfuncinv(0); d = qfuncinv(1); "
                "f = qfuncinv([0.5 0.15865525393145707])")
        self.assertAlmostEqual(scalar(e, "a"), 0.0, places=14)
        self.assertAlmostEqual(scalar(e, "b"), 2.0, places=12)
        self.assertTrue(math.isinf(scalar(e, "c"))
                        and scalar(e, "c") > 0)
        self.assertTrue(math.isinf(scalar(e, "d"))
                        and scalar(e, "d") < 0)
        np.testing.assert_allclose(arr(e, "f"), [[0.0, 1.0]],
                                   atol=1e-12)

    def test_errors(self):
        for src in ("a = qfunc(1i)", "a = qfunc()",
                    "a = qfuncinv(-0.1)", "a = qfuncinv(1.1)",
                    "a = qfuncinv(1i)"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


class TestBerawgn(unittest.TestCase):
    def test_psk_oqpsk(self):
        e = env("[b2, s2] = berawgn(0, 'psk', 2); "
                "[b4, s4] = berawgn(0, 'psk', 4, 'nondiff'); "
                "bo = berawgn(0, 'oqpsk', 'nondiff'); "
                "bd = berawgn(0, 'psk', 2, 'diff'); "
                "bv = berawgn([0 10], 'psk', 2)")
        self.assertAlmostEqual(scalar(e, "b2"), Q_SQRT2, places=14)
        self.assertAlmostEqual(scalar(e, "s2"), Q_SQRT2, places=14)
        self.assertAlmostEqual(scalar(e, "b4"), Q_SQRT2, places=14)
        self.assertAlmostEqual(
            scalar(e, "s4"), 2 * Q_SQRT2 - Q_SQRT2 ** 2, places=14)
        self.assertAlmostEqual(scalar(e, "bo"), Q_SQRT2, places=14)
        self.assertAlmostEqual(
            scalar(e, "bd"), 2 * Q_SQRT2 * (1 - Q_SQRT2), places=14)
        self.assertEqual(arr(e, "bv").shape, (1, 2))
        self.assertAlmostEqual(arr(e, "bv").ravel()[1],
                               3.872108215522035e-06, delta=1e-15)

    def test_psk8_ser_ber(self):
        # Craig integral SER at 6 dB and Gray BER = SER/3;
        # independently, SER must lie between the union bound
        # 2Q(sqrt(2*3*g)*sin(pi/8)) scaled down and that bound.
        e = env("[b, s] = berawgn(6, 'psk', 8, 'nondiff')")
        g = 10 ** 0.6
        bound = 2 * 0.5 * math.erfc(
            math.sqrt(2 * 3 * g) * math.sin(math.pi / 8)
            / math.sqrt(2))
        self.assertLess(scalar(e, "s"), bound)
        self.assertGreater(scalar(e, "s"), 0.8 * bound)
        self.assertAlmostEqual(scalar(e, "b"), scalar(e, "s") / 3,
                               places=15)

    def test_dpsk_fsk_msk(self):
        e = env("bd = berawgn(0, 'dpsk', 2); "
                "[b4, s4] = berawgn(0, 'dpsk', 4); "
                "bfc = berawgn(0, 'fsk', 2, 'coherent'); "
                "bfn = berawgn(0, 'fsk', 2, 'noncoherent'); "
                "[bf4, sf4] = berawgn(0, 'fsk', 4, 'coherent'); "
                "bm = berawgn(0, 'msk', 'on', 'coherent'); "
                "bmd = berawgn(0, 'msk', 'off', 'coherent'); "
                "br = berawgn(0, 'fsk', 2, 'coherent', -1)")
        self.assertAlmostEqual(scalar(e, "bd"), 0.5 / math.e,
                               places=14)
        # DQPSK exact Marcum value at 0 dB, SER just under 2*BER
        self.assertAlmostEqual(scalar(e, "b4"), 0.1639075303995849,
                               delta=2e-9)
        self.assertGreater(scalar(e, "s4"), 1.85 * scalar(e, "b4"))
        self.assertLess(scalar(e, "s4"), 2.0 * scalar(e, "b4"))
        self.assertAlmostEqual(scalar(e, "bfc"), Q1, places=14)
        self.assertAlmostEqual(scalar(e, "bfn"),
                               0.5 * math.exp(-0.5), places=14)
        # orthogonal 4-FSK: BER = SER * (M/2)/(M-1) = (2/3) SER
        self.assertAlmostEqual(scalar(e, "bf4"),
                               scalar(e, "sf4") * 2 / 3, places=14)
        self.assertAlmostEqual(scalar(e, "bm"), Q_SQRT2, places=14)
        self.assertAlmostEqual(
            scalar(e, "bmd"), 2 * Q_SQRT2 * (1 - Q_SQRT2),
            places=14)
        # rho = -1 is antipodal: coherent 2-FSK becomes BPSK
        self.assertAlmostEqual(scalar(e, "br"), Q_SQRT2, places=14)

    def test_pam_qam(self):
        q = 0.5 * math.erfc(math.sqrt(0.8) / math.sqrt(2))
        e = env("[bp, sp] = berawgn(0, 'pam', 4); "
                "[bq, sq] = berawgn(0, 'qam', 16); "
                "bq4 = berawgn(0, 'qam', 4)")
        self.assertAlmostEqual(scalar(e, "sp"), 1.5 * q, places=14)
        self.assertAlmostEqual(scalar(e, "bp"), 0.75 * q, places=14)
        self.assertAlmostEqual(scalar(e, "bq"), 0.75 * q, places=14)
        self.assertAlmostEqual(scalar(e, "sq"), 3 * q - 2.25 * q * q,
                               places=14)
        self.assertAlmostEqual(scalar(e, "bq4"), Q_SQRT2, places=14)

    def test_errors(self):
        for src in ("a = berawgn(0, 'psk', 3)",
                    "a = berawgn(0, 'psk', 8, 'diff')",
                    "a = berawgn(0, 'qam', 2)",
                    "a = berawgn(0, 'fsk', 128, 'noncoherent')",
                    "a = berawgn(0, 'xyz', 4)",
                    "a = berawgn(0, 'psk')",
                    "a = berawgn(0, 'fsk', 4, 'coherent', 0.5)",
                    "a = berawgn(0, 'msk', 'maybe')"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


class TestBerfading(unittest.TestCase):
    def test_rayleigh_closed_forms(self):
        e = env("b = berfading(0, 'psk', 2, 1); "
                "bq = berfading(0, 'psk', 4, 1); "
                "bd = berfading(0, 'dpsk', 1); "
                "b2 = berfading(0, 'psk', 2, 2); "
                "b0 = berfading(0, 'psk', 2, 0)")
        self.assertAlmostEqual(scalar(e, "b"),
                               0.5 * (1 - 1 / math.sqrt(2)),
                               delta=1e-10)
        self.assertAlmostEqual(scalar(e, "bq"), scalar(e, "b"),
                               delta=1e-10)
        self.assertAlmostEqual(scalar(e, "bd"), 0.25, delta=1e-10)
        mu = math.sqrt(0.5 / 1.5)
        closed = ((1 - mu) / 2) ** 2 * (1 + 2 * (1 + mu) / 2)
        self.assertAlmostEqual(scalar(e, "b2"), closed, delta=1e-10)
        self.assertAlmostEqual(scalar(e, "b0"), scalar(e, "b"),
                               delta=1e-12)

    def test_rician_limits(self):
        e = env("br = berfading(0, 'psk', 2, 1); "
                "bk0 = berfading(0, 'psk', 2, 1, 0); "
                "bk = berfading(0, 'psk', 2, 1, 10); "
                "baw = berawgn(0, 'psk', 2); "
                "bp = berfading(0, 'psk', 2, 1, 10, 0); "
                "bpp = berfading(0, 'psk', 2, 1, 10, 0.3)")
        self.assertAlmostEqual(scalar(e, "bk0"), scalar(e, "br"),
                               delta=1e-10)
        self.assertLess(scalar(e, "baw"), scalar(e, "bk"))
        self.assertLess(scalar(e, "bk"), scalar(e, "br"))
        self.assertAlmostEqual(scalar(e, "bp"), scalar(e, "bk"),
                               delta=1e-10)
        self.assertGreater(scalar(e, "bpp"), scalar(e, "bk"))

    def test_other_modulations(self):
        e = env("[bq, sq] = berfading(0, 'qam', 16, 1); "
                "baw = berawgn(0, 'qam', 16); "
                "[bf, sf] = berfading(0, 'fsk', 2, 1, 'coherent'); "
                "bfn = berfading(0, 'fsk', 2, 1, 'noncoherent'); "
                "bde = berfading(0, 'depsk', 2, 1); "
                "bpsk = berfading(0, 'psk', 2, 1)")
        self.assertGreater(scalar(e, "bq"), scalar(e, "baw"))
        self.assertGreater(scalar(e, "sq"), scalar(e, "bq"))
        # coherent BFSK in Rayleigh: (1/2)(1 - sqrt(g/(2+g))), g=1
        self.assertAlmostEqual(scalar(e, "bf"),
                               0.5 * (1 - 1 / math.sqrt(3)),
                               delta=1e-10)
        self.assertAlmostEqual(scalar(e, "sf"), scalar(e, "bf"),
                               delta=1e-12)
        # noncoherent BFSK in Rayleigh: 1/(2 + g) = 1/3 at g = 1
        self.assertAlmostEqual(scalar(e, "bfn"), 1 / 3, delta=1e-10)
        self.assertGreater(scalar(e, "bde"), scalar(e, "bpsk"))

    def test_errors(self):
        for src in ("a = berfading(0, 'psk', 2)",
                    "a = berfading(0, 'psk', 2, -1)",
                    "a = berfading(0, 'psk', 2, 1, -1)",
                    "a = berfading(0, 'depsk', 4, 1)",
                    "a = berfading(0, 'fsk', 2, 1, 'coherent', 0, -1)",
                    "a = berfading(0, 'psk', 4, 1, 1, 0.1)"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


class TestBerconfint(unittest.TestCase):
    def test_documented_example(self):
        e = env("[ber, interval] = berconfint(100, 10^6, 0.95); "
                "[b0, i0] = berconfint(0, 1000); "
                "[b1, i1] = berconfint(1000, 1000)")
        self.assertAlmostEqual(scalar(e, "ber"), 1e-4, places=15)
        iv = arr(e, "interval").ravel()
        self.assertEqual(arr(e, "interval").shape, (1, 2))
        self.assertAlmostEqual(iv[0], 8.1365e-05, delta=2e-8)
        self.assertAlmostEqual(iv[1], 1.2163e-04, delta=2e-8)
        self.assertEqual(scalar(e, "b0"), 0.0)
        self.assertEqual(arr(e, "i0").ravel()[0], 0.0)
        # 1 - 0.025^(1/1000) upper end with zero errors
        self.assertAlmostEqual(arr(e, "i0").ravel()[1],
                               1 - 0.025 ** (1 / 1000), delta=1e-12)
        self.assertEqual(scalar(e, "b1"), 1.0)
        self.assertEqual(arr(e, "i1").ravel()[1], 1.0)

    def test_errors(self):
        for src in ("a = berconfint(5, 4)", "a = berconfint(-1, 10)",
                    "a = berconfint(1, 10, 1.5)",
                    "a = berconfint(1, 0)"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
