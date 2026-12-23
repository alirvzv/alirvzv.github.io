#!/usr/bin/env python3
"""Guard for Plan-2 step 86: balanced realization and
model reduction.

balreal, hsvd, modred, xelim, balred, stabsep, augstate
and append were all undefined, so the documented Control
System Toolbox model-reduction workflow ([sysb,g] =
balreal(sys); sysr = modred(sysb, elim) / balred(sys, n);
[G1,G2] = stabsep(sys)) died at the first call although
tf, ss, gram and minreal existed.

Witnesses are hand-computed from the documented
definitions.  For ss(-1,1,1,0) both Gramians are 1/2, so
the single Hankel singular value is 0.5 and the balanced
realization is the system itself.  For A = diag(-1,-2),
B = [1;1], C = [1 1] the controllability and
observability Gramians are both [[1/2,1/3],[1/3,1/4]],
whose eigenvalues are (0.75 +- sqrt(0.75^2-4/72))/2,
about 0.7310 and 0.0190, and those are the Hankel
singular values.  Eliminating state 2 of that system by
truncation leaves 1/(s+1) (DC gain 1, not the original
1.5); MatchDC residualization adds D = -C2*A22^-1*B2 =
0.5, so the DC gain stays 1.5.  stabsep of
1/((s+1)(s-2)) splits into a stable part with pole -1
and an unstable part with pole 2 whose parallel sum is
the original.  augstate appends the state to the output
(C gains an identity block, D a zero block) and append
is the block-diagonal interconnection.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


DIAG = "ss(diag([-1 -2]), [1; 1], [1 1], 0)"


class TestHsvdBalreal(unittest.TestCase):
    def test_first_order(self):
        e = env("g = hsvd(ss(-1, 1, 1, 0))")
        np.testing.assert_allclose(arr(e, "g"), [[0.5]])

    def test_diag_system(self):
        e = env(f"g = hsvd({DIAG})")
        disc = np.sqrt(0.75 ** 2 - 4 / 72)
        np.testing.assert_allclose(
            arr(e, "g").ravel(),
            [(0.75 + disc) / 2, (0.75 - disc) / 2],
            rtol=1e-9)

    def test_balreal_grams_equal_diagonal(self):
        e = env(f"[sysb, g] = balreal({DIAG});"
                "wc = gram(sysb.A, sysb.B);"
                "wo = gram(sysb.A, sysb.C, 'o');"
                "dc = dcgain(sysb); p = pole(sysb)")
        np.testing.assert_allclose(
            arr(e, "wc"), np.diag(arr(e, "g").ravel()),
            atol=1e-9)
        np.testing.assert_allclose(
            arr(e, "wo"), np.diag(arr(e, "g").ravel()),
            atol=1e-9)
        np.testing.assert_allclose(arr(e, "dc"), [[1.5]])
        np.testing.assert_allclose(
            np.sort(arr(e, "p").ravel()), [-2, -1],
            atol=1e-9)

    def test_balreal_tf_input(self):
        e = env("[sysb, g] = balreal(tf(1, [1 1]));"
                "a = sysb.A; b = sysb.B; c = sysb.C")
        np.testing.assert_allclose(arr(e, "g"), [[0.5]])
        np.testing.assert_allclose(arr(e, "a"), [[-1]])
        np.testing.assert_allclose(
            abs(arr(e, "b") * arr(e, "c")), [[1]])

    def test_unstable_inf(self):
        e = env("g = hsvd(tf(1, [1 -2]));"
                "[sysb, gb] = balreal(tf(1, [1 -2]));"
                "p = pole(sysb)")
        self.assertTrue(np.isinf(arr(e, "g")[0, 0]))
        self.assertTrue(np.isinf(arr(e, "gb")[0, 0]))
        np.testing.assert_allclose(arr(e, "p"), [[2]],
                                   atol=1e-9)

    def test_discrete(self):
        # A=0.5,B=C=1: Wc = 1/(1-0.25) = 4/3 = Wo, g=4/3
        e = env("g = hsvd(ss(0.5, 1, 1, 0, 0.1))")
        np.testing.assert_allclose(arr(e, "g"), [[4 / 3]])


class TestModred(unittest.TestCase):
    def test_truncate(self):
        e = env(f"sysr = modred({DIAG}, 2, 'Truncate');"
                "dc = dcgain(sysr); p = pole(sysr)")
        np.testing.assert_allclose(arr(e, "dc"), [[1]])
        np.testing.assert_allclose(arr(e, "p"), [[-1]])

    def test_matchdc_default(self):
        e = env(f"sysr = modred({DIAG}, 2);"
                "dc = dcgain(sysr); d = sysr.D")
        np.testing.assert_allclose(arr(e, "dc"), [[1.5]])
        np.testing.assert_allclose(arr(e, "d"), [[0.5]])

    def test_legacy_del_and_logical_mask(self):
        e = env(f"sysr = modred({DIAG}, [false true],"
                " 'del'); dc = dcgain(sysr)")
        np.testing.assert_allclose(arr(e, "dc"), [[1]])

    def test_xelim_is_truncation(self):
        e = env(f"sysr = xelim({DIAG}, 2);"
                "dc = dcgain(sysr)")
        np.testing.assert_allclose(arr(e, "dc"), [[1]])

    def test_elim_all_states(self):
        e = env(f"sysr = modred({DIAG}, [1 2]);"
                "dc = dcgain(sysr); n = size(sysr.A, 1)")
        np.testing.assert_allclose(arr(e, "dc"), [[1.5]])
        np.testing.assert_allclose(arr(e, "n"), [[0]])

    def test_bad_elim_and_method(self):
        with self.assertRaises(EvalError):
            env(f"sysr = modred({DIAG}, 3)")
        with self.assertRaises(EvalError):
            env(f"sysr = modred({DIAG}, 2, 'bogus')")
        with self.assertRaises(EvalError):
            env(f"sysr = modred({DIAG}, [2 2])")

    def test_matchdc_integrator_rejected(self):
        with self.assertRaises(EvalError):
            env("sysr = modred(ss(diag([-1 0]), [1;1],"
                " [1 1], 0), 2)")


class TestBalred(unittest.TestCase):
    def test_order_one_matchdc(self):
        e = env(f"sysr = balred({DIAG}, 1);"
                "dc = dcgain(sysr); n = size(sysr.A, 1)")
        np.testing.assert_allclose(arr(e, "dc"), [[1.5]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "n"), [[1]])

    def test_elimination_name_value(self):
        e = env(f"sysr = balred({DIAG}, 1,"
                " 'Elimination', 'Truncate');"
                "n = size(sysr.A, 1); p = pole(sysr)")
        np.testing.assert_allclose(arr(e, "n"), [[1]])
        self.assertLess(arr(e, "p")[0, 0], 0)

    def test_full_order_keeps_dc(self):
        e = env(f"sysr = balred({DIAG}, 2);"
                "dc = dcgain(sysr)")
        np.testing.assert_allclose(arr(e, "dc"), [[1.5]],
                                   atol=1e-9)

    def test_bad_order(self):
        with self.assertRaises(EvalError):
            env(f"sysr = balred({DIAG}, 3)")
        with self.assertRaises(EvalError):
            env(f"sysr = balred({DIAG}, -1)")


class TestStabsep(unittest.TestCase):
    def test_split_and_sum(self):
        e = env("[g1, g2] = stabsep(tf(1, [1 -1 -2]));"
                "p1 = pole(g1); p2 = pole(g2);"
                "sys = parallel(g1, g2);"
                "dc = dcgain(sys)")
        np.testing.assert_allclose(arr(e, "p1"), [[-1]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "p2"), [[2]],
                                   atol=1e-9)
        # original DC: 1/((1)(-2)) = -0.5
        np.testing.assert_allclose(arr(e, "dc"), [[-0.5]],
                                   atol=1e-9)

    def test_all_stable(self):
        e = env(f"[g1, g2] = stabsep({DIAG});"
                "n1 = size(g1.A, 1); n2 = size(g2.A, 1);"
                "dc = dcgain(g1)")
        np.testing.assert_allclose(arr(e, "n1"), [[2]])
        np.testing.assert_allclose(arr(e, "n2"), [[0]])
        np.testing.assert_allclose(arr(e, "dc"), [[1.5]],
                                   atol=1e-9)

    def test_discrete_split(self):
        e = env("[g1, g2] = stabsep("
                "ss(diag([0.5 2]), [1;1], [1 1], 0, 0.1));"
                "p1 = pole(g1); p2 = pole(g2)")
        np.testing.assert_allclose(arr(e, "p1"), [[0.5]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "p2"), [[2]],
                                   atol=1e-9)


class TestAugstateAppend(unittest.TestCase):
    def test_augstate(self):
        e = env("sysa = augstate(ss(-1, 1, 2, 0));"
                "c = sysa.C; d = sysa.D; a = sysa.A")
        np.testing.assert_allclose(arr(e, "c"), [[2], [1]])
        np.testing.assert_allclose(arr(e, "d"), [[0], [0]])
        np.testing.assert_allclose(arr(e, "a"), [[-1]])

    def test_append_block_diagonal(self):
        e = env("sys = append(tf(1, [1 1]),"
                " tf(1, [1 2]));"
                "a = sys.A; b = sys.B; c = sys.C; d = sys.D")
        np.testing.assert_allclose(
            arr(e, "a"), [[-1, 0], [0, -2]])
        np.testing.assert_allclose(
            arr(e, "b"), [[1, 0], [0, 1]])
        np.testing.assert_allclose(
            arr(e, "c"), [[1, 0], [0, 1]])
        np.testing.assert_allclose(arr(e, "d"),
                                   np.zeros((2, 2)))

    def test_append_ts_mismatch(self):
        with self.assertRaises(EvalError):
            env("sys = append(tf(1, [1 1]),"
                " tf(1, [1 -0.5], 0.1))")

    def test_append_needs_two(self):
        with self.assertRaises(EvalError):
            env("sys = append(tf(1, [1 1]))")


if __name__ == "__main__":
    unittest.main()
