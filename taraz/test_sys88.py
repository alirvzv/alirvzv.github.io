#!/usr/bin/env python3
"""Guard for Plan-2 step 88: regulator/estimator design
and Kalman decompositions.

lqry, lqrd, lqi, reg, lqe, ctrbf, obsvf and lyapchol
were all undefined, so a real MATLAB script designing an
output-weighted or integral LQ regulator, forming the
regulator from gains, designing a Kalman estimator,
decomposing into controllable/observable parts or taking
a Cholesky factor of a Lyapunov solution died at the
first call although lqr, dlqr, kalmd and lyap existed.

Witnesses are hand-computed from the documented
definitions.  For ss(-1,1,1,0) with Q = R = 1 the ARE
-2S - S^2 + 1 = 0 gives S = K = sqrt(2)-1 and closed
pole -sqrt(2); lqry (y = x) and lqe (dual) share it.
lqrd at Ts = 1: Ad = e^-1, Bd = 1-e^-1, and the exact
sampled cost weights are Qd = (1-e^-2)/2,
Nd = integral e^-t(1-e^-t) dt, Rd = 1 + integral
(1-e^-t)^2 dt over [0,1]; K then solves the scalar DARE.
reg(ss(-1,1,1,0), 2, 3) has A = -1-2-3 = -6, B = 3,
C = -2, DC gain -1.  ctrbf of diag(-1,-2), B = [1;0]
has one controllable state (the -1 mode) and Bbar with
only its controllable entry nonzero; obsvf of the same A
with C = [1 0] has one observable state.  lyapchol of
A = diag(-1,-2), Q = I: X = diag(1/2, 1/4), so
R = diag(1/sqrt(2), 1/2) with R'R = X.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


SYS = "ss(-1, 1, 1, 0)"
S1 = math.sqrt(2) - 1


class TestLqry(unittest.TestCase):
    def test_witness(self):
        e = env(f"[K, S, e] = lqry({SYS}, 1, 1)")
        np.testing.assert_allclose(arr(e, "K"), [[S1]],
                                   atol=1e-10)
        np.testing.assert_allclose(arr(e, "S"), [[S1]],
                                   atol=1e-10)
        np.testing.assert_allclose(arr(e, "e"),
                                   [[-math.sqrt(2)]],
                                   atol=1e-10)

    def test_output_scaling(self):
        # y = 2x, Q = 1: state weight 4, ARE
        # -2S - S^2 + 4 = 0, S = sqrt(5)-1
        e = env("[K, S] = lqry(ss(-1, 1, 2, 0), 1, 1)")
        np.testing.assert_allclose(
            arr(e, "K"), [[math.sqrt(5) - 1]], atol=1e-10)

    def test_discrete(self):
        # dlqr(0.5, 1, 1, 1): DARE S = 0.25S + 1 -
        # 0.25 S^2/(1+S); K = 0.5 S/(1+S), pole 0.5-K
        e = env("[K, S, e] = lqry(ss(0.5, 1, 1, 0, 1),"
                " 1, 1); resid = S - (0.25*S + 1"
                " - 0.25*S^2/(1+S))")
        self.assertAlmostEqual(float(arr(e, "resid")),
                               0.0, places=10)
        K = float(arr(e, "K"))
        self.assertAlmostEqual(float(arr(e, "e")),
                               0.5 - K, places=10)
        self.assertTrue(0 < K < 0.5)

    def test_bad_q_rejected(self):
        with self.assertRaises(EvalError):
            env(f"K = lqry({SYS}, eye(2), 1)")


class TestLqrd(unittest.TestCase):
    def test_witness_ts1(self):
        e = env(f"[K, S, e] = lqrd({SYS}, 1, 1, 1)")
        Ad = math.exp(-1)
        Bd = 1 - Ad
        Qd = (1 - math.exp(-2)) / 2
        Nd = (1 - Ad) - (1 - math.exp(-2)) / 2
        Rd = 1 + 1 - 2 * (1 - Ad) + (1 - math.exp(-2)) / 2
        # scalar DARE by fixed-point-free quadratic solve:
        # S = Qd + Ad^2 S - (Ad Bd S + Nd)^2/(Rd + Bd^2 S)
        # solve with numpy roots of the expanded equation
        # (S-Qd)(Rd+Bd^2 S) + (Ad Bd S+Nd)^2 - Ad^2 S(Rd+Bd^2 S)=0
        c2 = Bd**2 + (Ad * Bd)**2 - Ad**2 * Bd**2
        c1 = Rd - Qd * Bd**2 + 2 * Ad * Bd * Nd \
            - Ad**2 * Rd
        c0 = -Qd * Rd + Nd**2
        roots = np.roots([c2, c1, c0])
        S = max(r.real for r in roots
                if abs(r.imag) < 1e-9)
        K = (Bd * S * Ad + Nd) / (Rd + Bd**2 * S)
        np.testing.assert_allclose(arr(e, "S"), [[S]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "K"), [[K]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "e"),
                                   [[Ad - Bd * K]],
                                   atol=1e-9)

    def test_small_ts_approaches_continuous(self):
        e = env(f"K = lqrd({SYS}, 1, 1, 0.001)")
        self.assertAlmostEqual(float(arr(e, "K")), S1,
                               delta=2e-3)

    def test_discrete_rejected(self):
        with self.assertRaises(EvalError):
            env("K = lqrd(ss(0.5, 1, 1, 0, 1), 1, 1, 1)")


class TestLqi(unittest.TestCase):
    def test_witness_residual(self):
        e = env(f"[K, S, e] = lqi({SYS}, eye(2), 1)")
        K = arr(e, "K")
        S = arr(e, "S")
        self.assertEqual(K.shape, (1, 2))
        # augmented plant Aa = [-1 0; -1 0], Ba = [1; 0]
        Aa = np.array([[-1.0, 0.0], [-1.0, 0.0]])
        Ba = np.array([[1.0], [0.0]])
        resid = Aa.T @ S + S @ Aa - S @ Ba @ Ba.T @ S \
            + np.eye(2)
        np.testing.assert_allclose(resid, np.zeros((2, 2)),
                                   atol=1e-9)
        np.testing.assert_allclose(K, Ba.T @ S, atol=1e-9)
        poles = np.linalg.eigvals(Aa - Ba @ K)
        self.assertTrue(np.all(poles.real < 0))
        # integral gain in u = -K[x; xi], xi' = r - y:
        # Ki = -1 exactly here, so -Ki*xi is the
        # positive integral action on the error
        self.assertAlmostEqual(K[0, 1], -1.0, places=9)

    def test_discrete_rejected(self):
        with self.assertRaises(EvalError):
            env("K = lqi(ss(0.5, 1, 1, 0, 1), eye(2), 1)")


class TestReg(unittest.TestCase):
    def test_witness(self):
        e = env(f"rsys = reg({SYS}, 2, 3);"
                "a = rsys.A; b = rsys.B; c = rsys.C;"
                "d = rsys.D; dc = dcgain(rsys);"
                "p = pole(rsys)")
        np.testing.assert_allclose(arr(e, "a"), [[-6]])
        np.testing.assert_allclose(arr(e, "b"), [[3]])
        np.testing.assert_allclose(arr(e, "c"), [[-2]])
        np.testing.assert_allclose(arr(e, "d"), [[0]])
        np.testing.assert_allclose(arr(e, "dc"), [[-1]])
        np.testing.assert_allclose(arr(e, "p"), [[-6]])

    def test_bad_gain_rejected(self):
        with self.assertRaises(EvalError):
            env(f"rsys = reg({SYS}, [1 2], 3)")


class TestLqe(unittest.TestCase):
    def test_witness(self):
        e = env("[L, P, E] = lqe(-1, 1, 1, 1, 1)")
        np.testing.assert_allclose(arr(e, "L"), [[S1]],
                                   atol=1e-10)
        np.testing.assert_allclose(arr(e, "P"), [[S1]],
                                   atol=1e-10)
        np.testing.assert_allclose(arr(e, "E"),
                                   [[-math.sqrt(2)]],
                                   atol=1e-10)

    def test_cross_term(self):
        # Nn shifts the gain: L = (P C' + G Nn)/Rn with
        # ARE A P + P A' - (P C' + G Nn)(...)'/Rn
        #     + G Qn G' = 0; check residual independently
        e = env("[L, P] = lqe(-1, 1, 1, 2, 1, 0.5)")
        P = float(arr(e, "P"))
        L = float(arr(e, "L"))
        self.assertAlmostEqual(L, P + 0.5, places=10)
        self.assertAlmostEqual(
            -2 * P - (P + 0.5) ** 2 + 2, 0.0, places=9)


class TestCtrbfObsvf(unittest.TestCase):
    def test_ctrbf_witness(self):
        e = env("[Abar, Bbar, Cbar, T, k] = ctrbf("
                "diag([-1 -2]), [1; 0], [1 1])")
        Abar, Bbar = arr(e, "Abar"), arr(e, "Bbar")
        k = arr(e, "k")
        self.assertEqual(int(np.sum(k)), 1)
        # uncontrollable first: Bbar top entry 0,
        # Abar block upper triangular, diag {-2, -1}
        self.assertAlmostEqual(Bbar[0, 0], 0.0, places=9)
        self.assertAlmostEqual(abs(Bbar[1, 0]), 1.0,
                               places=9)
        self.assertAlmostEqual(Abar[1, 0], 0.0, places=9)
        np.testing.assert_allclose(
            np.sort(np.diag(Abar)), [-2, -1], atol=1e-9)
        T = arr(e, "T")
        np.testing.assert_allclose(T @ T.T, np.eye(2),
                                   atol=1e-9)

    def test_ctrbf_full(self):
        e = env("[Abar, Bbar, Cbar, T, k] = ctrbf("
                "diag([-1 -2]), [1; 1], [1 1])")
        self.assertEqual(int(np.sum(arr(e, "k"))), 2)

    def test_obsvf_witness(self):
        e = env("[Abar, Bbar, Cbar, T, k] = obsvf("
                "diag([-1 -2]), [1; 1], [1 0])")
        Abar, Cbar = arr(e, "Abar"), arr(e, "Cbar")
        self.assertEqual(int(np.sum(arr(e, "k"))), 1)
        # observable first: Cbar = [c 0], Abar lower
        # block triangular, diag {-1, -2}
        self.assertAlmostEqual(Cbar[0, 1], 0.0, places=9)
        self.assertAlmostEqual(abs(Cbar[0, 0]), 1.0,
                               places=9)
        self.assertAlmostEqual(Abar[0, 1], 0.0, places=9)
        np.testing.assert_allclose(
            np.sort(np.diag(Abar)), [-2, -1], atol=1e-9)


class TestLyapchol(unittest.TestCase):
    def test_witness(self):
        e = env("R = lyapchol(diag([-1 -2]), eye(2))")
        np.testing.assert_allclose(
            arr(e, "R"),
            np.diag([1 / math.sqrt(2), 0.5]), atol=1e-10)

    def test_factor_form(self):
        # lyapchol(A, B) with non-square B solves with
        # Q = B B': B = [sqrt(2); 0] gives Q = diag(2, 0),
        # X = diag(1, 0), so R'R = diag(1, 0), R upper
        e = env("R = lyapchol(diag([-1 -2]), [sqrt(2); 0])")
        R = arr(e, "R")
        np.testing.assert_allclose(R.T @ R,
                                   np.diag([1.0, 0.0]),
                                   atol=1e-10)
        self.assertAlmostEqual(R[1, 0], 0.0, places=10)

    def test_unstable_rejected(self):
        with self.assertRaises(EvalError):
            env("R = lyapchol(1, 1)")


if __name__ == "__main__":
    unittest.main()
