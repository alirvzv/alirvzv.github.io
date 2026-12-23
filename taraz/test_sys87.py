#!/usr/bin/env python3
"""Guard for Plan-2 step 87: canonical forms, resampling
and mode separation.

canon, ss2zp, d2d, modsep, freqsep, sminreal, issiso
and order were all undefined, so a real MATLAB script
putting a model in modal/companion form, extracting
zeros/poles/gain from state space, resampling a discrete
model, splitting slow/fast modes or structurally reducing
a realization died at the first call although tf, ss,
stabsep and c2d existed.

Witnesses are hand-computed from the documented
definitions.  A = diag(-1,-2), B = [1;1], C = [1 1] has
H(s) = (2s+3)/((s+1)(s+2)), so ss2zp gives zero -1.5,
poles -1 and -2 and gain 2, and its modal form is itself.
The companion form of 1/(s^2+3s+2) is A = [0 1; -2 -3],
B = [0;1], C = [1 0].  ss(0.5,0.5,1,0) with Ts = 1 has
DC gain 1; resampled at Ts = 2 by zero-order hold the
pole is 0.25 and B is 0.75 so the DC gain stays 1.
freqsep of poles -1 and -10 at cutoff 5 puts -1 in the
slow part and -10 in the fast part, and the parallel sum
is the original.  sminreal of diag(-1,-2,-3) with
B = [1;0;1] and C = [1 1 0] keeps only state 1, because
state 2 is unreachable from the input and state 3 cannot
reach the output.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


DIAG = "ss(diag([-1 -2]), [1; 1], [1 1], 0)"


class TestCanon(unittest.TestCase):
    def test_modal_diag(self):
        e = env(f"[sysc, T] = canon({DIAG});"
                "a = sysc.A; b = sysc.B; c = sysc.C;"
                "dc = dcgain(sysc)")
        np.testing.assert_allclose(
            np.sort(np.diag(arr(e, "a"))), [-2, -1],
            atol=1e-9)
        # off-diagonal of the modal A vanishes
        a = arr(e, "a")
        np.testing.assert_allclose(
            a - np.diag(np.diag(a)), np.zeros((2, 2)),
            atol=1e-9)
        np.testing.assert_allclose(arr(e, "dc"), [[1.5]])

    def test_modal_complex_pair(self):
        e = env("[sysc, T] = canon(ss([0 1; -1 0],"
                " [0; 1], [1 0], 0), 'modal'); a = sysc.A;"
                "p = pole(sysc)")
        a = arr(e, "a")
        # 2x2 block [sigma omega; -omega sigma], sigma=0
        self.assertAlmostEqual(a[0, 0], 0.0, places=9)
        self.assertAlmostEqual(a[1, 1], 0.0, places=9)
        self.assertAlmostEqual(abs(a[0, 1]), 1.0, places=9)
        self.assertAlmostEqual(a[0, 1], -a[1, 0], places=9)

    def test_companion(self):
        e = env("[sysc, T] = canon(tf(1, [1 3 2]),"
                " 'companion'); a = sysc.A; b = sysc.B;"
                "c = sysc.C; dc = dcgain(sysc)")
        np.testing.assert_allclose(
            arr(e, "a"), [[0, 1], [-2, -3]], atol=1e-9)
        np.testing.assert_allclose(
            arr(e, "b"), [[0], [1]], atol=1e-9)
        np.testing.assert_allclose(
            arr(e, "c"), [[1, 0]], atol=1e-9)
        np.testing.assert_allclose(arr(e, "dc"), [[0.5]])

    def test_companion_mimo_rejected(self):
        with self.assertRaises(EvalError):
            env("sysc = canon(ss(diag([-1 -2]), eye(2),"
                " eye(2), zeros(2)), 'companion')")

    def test_bad_form_rejected(self):
        with self.assertRaises(EvalError):
            env(f"sysc = canon({DIAG}, 'diagonal')")


class TestSs2zp(unittest.TestCase):
    def test_witness(self):
        e = env("[z, p, k] = ss2zp(diag([-1 -2]),"
                " [1; 1], [1 1], 0)")
        np.testing.assert_allclose(arr(e, "z"), [[-1.5]])
        np.testing.assert_allclose(
            np.sort(arr(e, "p").ravel()), [-2, -1])
        np.testing.assert_allclose(arr(e, "k"), [[2]])

    def test_input_index(self):
        # second input drives only the -2 mode:
        # H = 1/(s+2) for that channel through C = [1 1]
        e = env("[z, p, k] = ss2zp(diag([-1 -2]),"
                " eye(2), [1 1], 0, 2)")
        np.testing.assert_allclose(
            np.sort(arr(e, "p").ravel()), [-2, -1])
        # zero cancels the -1 pole: z = -1, k = 1
        np.testing.assert_allclose(arr(e, "z"), [[-1]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "k"), [[1]])


class TestD2d(unittest.TestCase):
    def test_zoh_double_period(self):
        e = env("sysd = d2d(ss(0.5, 0.5, 1, 0, 1), 2);"
                "a = sysd.A; b = sysd.B; ts = sysd.Ts;"
                "dc = dcgain(sysd)")
        np.testing.assert_allclose(arr(e, "a"), [[0.25]],
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "b"), [[0.75]],
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "ts"), [[2]])
        np.testing.assert_allclose(arr(e, "dc"), [[1]])

    def test_tustin_keeps_dc(self):
        e = env("sysd = d2d(ss(0.5, 0.5, 1, 0, 1), 0.5,"
                " 'tustin'); dc = dcgain(sysd);"
                "p = pole(sysd)")
        np.testing.assert_allclose(arr(e, "dc"), [[1]],
                                   atol=1e-9)
        self.assertLess(abs(arr(e, "p").ravel()[0]), 1)

    def test_continuous_rejected(self):
        with self.assertRaises(EvalError):
            env("sysd = d2d(tf(1, [1 1]), 0.1)")


class TestSep(unittest.TestCase):
    def test_freqsep(self):
        e = env("[gs, gf] = freqsep("
                "ss(diag([-1 -10]), [1; 1], [1 1], 0), 5);"
                "ps = pole(gs); pf = pole(gf);"
                "dc = dcgain(parallel(gs, gf))")
        np.testing.assert_allclose(arr(e, "ps"), [[-1]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "pf"), [[-10]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "dc"), [[1.1]],
                                   atol=1e-9)

    def test_modsep_region(self):
        e = env("[g1, g2] = modsep("
                "ss(diag([-1 -10]), [1; 1], [1 1], 0),"
                " @(p) real(p) + 5);"
                "p1 = pole(g1); p2 = pole(g2)")
        np.testing.assert_allclose(arr(e, "p1"), [[-10]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "p2"), [[-1]],
                                   atol=1e-9)


class TestSminreal(unittest.TestCase):
    def test_structural(self):
        e = env("sysr = sminreal(ss(diag([-1 -2 -3]),"
                " [1; 0; 1], [1 1 0], 0)); a = sysr.A;"
                "dc = dcgain(sysr)")
        np.testing.assert_allclose(arr(e, "a"), [[-1]])
        np.testing.assert_allclose(arr(e, "dc"), [[1]])

    def test_coupled_path_kept(self):
        # state 2 has no direct input but is driven by
        # state 1 and reaches the output: nothing drops
        e = env("sysr = sminreal(ss([-1 0; 1 -2],"
                " [1; 0], [0 1], 0)); a = sysr.A")
        self.assertEqual(arr(e, "a").shape, (2, 2))


class TestQueries(unittest.TestCase):
    def test_issiso_order(self):
        e = env(f"s1 = issiso({DIAG});"
                "s2 = issiso(ss(diag([-1 -2]), eye(2),"
                " [1 1], [0 0]));"
                f"o1 = order({DIAG});"
                "o2 = order(tf(1, [1 3 2]));"
                "o3 = order(tf(2, 1))")
        self.assertTrue(bool(np.asarray(e["s1"]).ravel()[0]))
        self.assertFalse(bool(np.asarray(e["s2"]).ravel()[0]))
        np.testing.assert_allclose(arr(e, "o1"), [[2]])
        np.testing.assert_allclose(arr(e, "o2"), [[2]])
        np.testing.assert_allclose(arr(e, "o3"), [[0]])


if __name__ == "__main__":
    unittest.main()
