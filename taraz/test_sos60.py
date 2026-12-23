#!/usr/bin/env python3
"""Guard for Plan-2 step 60: second-order sections and friends.

zp2sos/tf2sos/sos2tf/sos2zp/zp2ss/sos2ss/ss2sos, cheb2ord,
besself and firls were undefined, so a real MATLAB script that
designs a filter and then converts it to second-order sections
for sosfilt (which already existed), asks the Chebyshev-II
order, designs a Bessel filter, or designs a least-squares FIR
died at the first such call.  Witnesses are hand-computed:
zp2sos([], -0.5, 2) is one section [1 0 0 1 0.5 0] with gain 2;
a complex pole pair 0.5+-0.5i gives denominator [1 -1 0.5];
tf2sos([0 1], [1 1]) keeps the one-sample delay in the section
numerator; sos2tf of two sections multiplies out by hand;
besself(2, 1) is 3/(s^2+3s+3) (group delay 1 at DC, the
besselap normalisation); firls(2, [0 1], [1 1]) is [0 1 0]
exactly, and a firls lowpass beats fir1 of the same order in
weighted least-squares error against the brick wall.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def col(e, name):
    return np.asarray(e[name]).ravel()


def mat(e, name):
    return np.asarray(e[name], dtype=float)


class TestZp2Sos(unittest.TestCase):
    def test_single_pole_gain_separate(self):
        e = env("[sos, g] = zp2sos([], -0.5, 2);")
        self.assertTrue(np.allclose(mat(e, "sos"),
                                    [[1, 0, 0, 1, 0.5, 0]]))
        self.assertTrue(np.allclose(col(e, "g"), [2]))

    def test_complex_pair(self):
        e = env("[sos, g] = zp2sos([1i; -1i], "
                "[0.5+0.5i; 0.5-0.5i], 1);")
        self.assertTrue(np.allclose(mat(e, "sos"),
                                    [[1, 0, 1, 1, -1, 0.5]]))
        self.assertTrue(np.allclose(col(e, "g"), [1]))

    def test_two_real_poles_one_section_and_direction(self):
        e = env("[sos, g] = zp2sos([], [0.9; 0.1], 1);"
                "[sos2, g2] = zp2sos([], [0.9; 0.5; 0.1; -0.2], 3,"
                " 'down');"
                "[sos3, g3] = zp2sos([], [0.9; 0.5; 0.1; -0.2], 3,"
                " 'up');")
        self.assertTrue(np.allclose(mat(e, "sos"),
                                    [[1, 0, 0, 1, -1.0, 0.09]]))
        # 'down': section with poles closest to unit circle first
        self.assertAlmostEqual(abs(mat(e, "sos2")[0, 5]), 0.45)
        self.assertAlmostEqual(abs(mat(e, "sos3")[0, 5]), 0.02)
        self.assertTrue(np.allclose(col(e, "g2"), [3]))

    def test_roundtrip_through_sos2zp(self):
        e = env("[sos, g] = zp2sos([0.2; -0.3], [0.9; -0.4], 5);"
                "[z, p, k] = sos2zp(sos, g);")
        self.assertTrue(np.allclose(sorted(col(e, "z").real),
                                    [-0.3, 0.2]))
        self.assertTrue(np.allclose(sorted(col(e, "p").real),
                                    [-0.4, 0.9]))
        self.assertTrue(np.allclose(col(e, "k"), [5]))

    def test_bad_direction_and_scale(self):
        with self.assertRaises(EvalError):
            env("[sos, g] = zp2sos([], -0.5, 1, 'sideways');")
        with self.assertRaises(EvalError):
            env("[sos, g] = zp2sos([], -0.5, 1, 'up', 'inf');")


class TestTfSos(unittest.TestCase):
    def test_tf2sos_delay_kept(self):
        e = env("[sos, g] = tf2sos([0 1], [1 1]);"
                "[b, a] = sos2tf(sos, g);")
        self.assertTrue(np.allclose(mat(e, "sos"),
                                    [[0, 1, 0, 1, 1, 0]]))
        self.assertTrue(np.allclose(col(e, "g"), [1]))
        # sos2tf pads to 2L+1 coefficients
        self.assertTrue(np.allclose(col(e, "b"), [0, 1, 0]))
        self.assertTrue(np.allclose(col(e, "a"), [1, 1, 0]))

    def test_sos2tf_two_sections_by_hand(self):
        # (1+0.5z^-1)(1-0.5z^-1) = 1 - 0.25 z^-2, gain 2
        e = env("sos = [1 0.5 0 1 0 0; 1 -0.5 0 1 0 0];"
                "[b, a] = sos2tf(sos, 2);"
                "[b1, a1] = sos2tf(sos);")
        self.assertTrue(np.allclose(col(e, "b"), [2, 0, -0.5, 0, 0]))
        self.assertTrue(np.allclose(col(e, "a"), [1, 0, 0, 0, 0]))
        self.assertTrue(np.allclose(col(e, "b1"), [1, 0, -0.25, 0, 0]))

    def test_butter_roundtrip_and_sosfilt(self):
        e = env("[b, a] = butter(4, 0.4);"
                "[sos, g] = tf2sos(b, a);"
                "[b2, a2] = sos2tf(sos, g);"
                "x = [1 zeros(1, 31)];"
                "y1 = filter(b, a, x); y2 = g * sosfilt(sos, x);")
        self.assertEqual(mat(e, "sos").shape, (2, 6))
        b, a = col(e, "b"), col(e, "a")
        b2, a2 = col(e, "b2"), col(e, "a2")
        self.assertTrue(np.allclose(b2[:len(b)], b, atol=1e-10))
        self.assertTrue(np.allclose(a2[:len(a)], a, atol=1e-10))
        self.assertTrue(np.allclose(col(e, "y1"), col(e, "y2"),
                                    atol=1e-12))

    def test_sos2zp_single_section(self):
        e = env("[z, p, k] = sos2zp([1 0 0 1 -0.5 0]);")
        self.assertTrue(np.allclose(sorted(col(e, "z").real),
                                    [0, 0]))
        self.assertTrue(np.allclose(sorted(col(e, "p").real),
                                    [0, 0.5]))
        self.assertTrue(np.allclose(col(e, "k"), [1]))


class TestStateSpaceSos(unittest.TestCase):
    def test_zp2ss(self):
        e = env("[A, B, C, D] = zp2ss([], -0.5, 2);"
                "[A2, B2, C2, D2] = zp2ss(0, 0.5, 1);")
        self.assertTrue(np.allclose(mat(e, "A"), [[-0.5]]))
        self.assertTrue(np.allclose(mat(e, "B"), [[1]]))
        self.assertTrue(np.allclose(mat(e, "C"), [[2]]))
        self.assertTrue(np.allclose(mat(e, "D"), [[0]]))
        # z/(z-0.5) = 1 + 0.5/(z-0.5)
        self.assertTrue(np.allclose(mat(e, "D2"), [[1]]))
        self.assertTrue(np.allclose(mat(e, "C2"), [[0.5]]))

    def test_sos2ss_and_ss2sos(self):
        e = env("[A, B, C, D] = sos2ss([1 0 0 1 -0.5 0]);"
                "[sos, g] = ss2sos(A, B, C, D);"
                "[b, a] = sos2tf(sos, g);")
        self.assertTrue(np.allclose(mat(e, "A"), [[0.5]]))
        # 1/(1-0.5z^-1) = z/(z-0.5) = 1 + 0.5/(z-0.5)
        self.assertTrue(np.allclose(mat(e, "C"), [[0.5]]))
        self.assertTrue(np.allclose(mat(e, "D"), [[1]]))
        self.assertTrue(np.allclose(col(e, "b"), [1, 0, 0]))
        self.assertTrue(np.allclose(col(e, "a"), [1, -0.5, 0]))


class TestCheb2OrdBesself(unittest.TestCase):
    def test_cheb2ord_meets_spec_and_minimal(self):
        e = env("[n, Wn] = cheb2ord(0.4, 0.6, 3, 40);"
                "[b, a] = cheby2(n, 40, Wn);"
                "h = freqz(b, a, [0.4 0.6] * pi);"
                "[b1, a1] = cheby2(n - 1, 40, Wn);"
                "h1 = freqz(b1, a1, [0.4 0.6] * pi);")
        n = int(col(e, "n")[0])
        self.assertEqual(n, 5)
        db = 20 * np.log10(np.abs(col(e, "h")))
        self.assertGreaterEqual(db[0], -3.0 - 1e-9)
        self.assertLessEqual(db[1], -40.0 + 1e-6)
        db1 = 20 * np.log10(np.abs(col(e, "h1")))
        self.assertTrue(db1[0] < -3.0 or db1[1] > -40.0)

    def test_cheb2ord_analog_and_bandpass(self):
        e = env("[n, Wn] = cheb2ord(2, 3, 3, 40, 's');"
                "[n2, Wn2] = cheb2ord([0.3 0.7], [0.2 0.8], 3, 40);")
        self.assertEqual(int(col(e, "n")[0]), 6)
        self.assertTrue(2 < col(e, "Wn")[0] < 3)
        self.assertEqual(int(col(e, "n2")[0]), 5)
        wn2 = col(e, "Wn2")
        self.assertTrue(0.2 < wn2[0] < 0.3 < 0.7 < wn2[1] < 0.8)

    def test_besself_hand_values(self):
        e = env("[b, a] = besself(2, 1);"
                "[b1, a1] = besself(1, 2);"
                "[bh, ah] = besself(2, 1, 'high');"
                "[z, p, k] = besself(2, 1);")
        self.assertTrue(np.allclose(col(e, "b"), [0, 0, 3]))
        self.assertTrue(np.allclose(col(e, "a"), [1, 3, 3]))
        self.assertTrue(np.allclose(col(e, "b1"), [0, 2]))
        self.assertTrue(np.allclose(col(e, "a1"), [1, 2]))
        self.assertTrue(np.allclose(col(e, "bh"), [1, 0, 0]))
        # lp2hp s -> 1/s: 3s^2/(3s^2+3s+1) = s^2/(s^2+s+1/3)
        self.assertTrue(np.allclose(col(e, "ah"), [1, 1, 1/3]))
        self.assertEqual(len(col(e, "z")), 0)
        # poles of s^2+3s+3
        p = sorted(col(e, "p"), key=lambda v: v.imag)
        self.assertTrue(np.allclose(
            p, [-1.5 - 0.5j * math.sqrt(3),
                -1.5 + 0.5j * math.sqrt(3)]))
        self.assertTrue(np.allclose(col(e, "k"), [3]))


class TestFirls(unittest.TestCase):
    def test_exact_flat(self):
        e = env("b = firls(2, [0 1], [1 1]);"
                "b0 = firls(0, [0 1], [2 2]);"
                "b1 = firls(3, [0 1], [1 1]);")
        self.assertTrue(np.allclose(col(e, "b"), [0, 1, 0],
                                    atol=1e-12))
        self.assertTrue(np.allclose(col(e, "b0"), [2], atol=1e-12))
        # type-II (even length) cannot be flat at Nyquist; the LS
        # fit of a constant is still symmetric
        b1 = col(e, "b1")
        self.assertTrue(np.allclose(b1, b1[::-1], atol=1e-12))

    def test_lowpass_symmetric_and_beats_fir1_in_ls(self):
        e = env("b = firls(10, [0 0.5 0.6 1], [1 1 0 0]);"
                "bw = firls(10, [0 0.5 0.6 1], [1 1 0 0], [1 10]);"
                "bf = fir1(10, 0.55);")
        b, bw, bf = col(e, "b"), col(e, "bw"), col(e, "bf")
        self.assertTrue(np.allclose(b, b[::-1], atol=1e-12))
        # LS overshoot at DC for this sharp transition is
        # 1.0572 by an independent dense-grid solve
        self.assertAlmostEqual(float(np.sum(b)), 1.0572, delta=0.001)

        def ls_err(h, wts=(1.0, 1.0)):
            # weighted LS error vs the brick wall on the two bands,
            # dense grid (independent of the solver's integrals)
            w = np.linspace(0, np.pi, 20001)
            amp = np.abs(np.exp(-1j * np.outer(w, np.arange(len(h))))
                         @ h)
            err = 0.0
            for (f1, f2, want, wt) in [(0, 0.5, 1, wts[0]),
                                       (0.6, 1, 0, wts[1])]:
                m = (w >= f1 * np.pi) & (w <= f2 * np.pi)
                err += wt * np.trapz((amp[m] - want) ** 2, w[m])
            return err

        self.assertLess(ls_err(b), ls_err(bf))
        # weighting the stopband 10x trades passband for stopband
        self.assertLess(ls_err(bw, (0, 1)), ls_err(b, (0, 1)))
        self.assertLess(ls_err(bw, (1, 10)), ls_err(b, (1, 10)))

    def test_hilbert_antisymmetric(self):
        e = env("b = firls(10, [0.1 0.9], [1 1], 'hilbert');")
        b = col(e, "b")
        self.assertTrue(np.allclose(b, -b[::-1], atol=1e-12))
        self.assertAlmostEqual(float(b[5]), 0.0, places=12)
        w = 0.5 * np.pi
        h = np.sum(b * np.exp(-1j * w * np.arange(len(b))))
        # Hilbert: magnitude ~1 at band centre, phase -90 deg
        # beyond the linear-phase delay of 5 samples
        self.assertAlmostEqual(abs(h), 1.0, delta=0.05)

    def test_bad_bands(self):
        with self.assertRaises(EvalError):
            env("b = firls(10, [0 0.5 0.4 1], [1 1 0 0]);")
        with self.assertRaises(EvalError):
            env("b = firls(10, [0 1], [1 1], [1 2]);")


if __name__ == "__main__":
    unittest.main()
