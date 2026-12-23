#!/usr/bin/env python3
"""Guard for Plan-2 step 59: documented MATLAB filter analysis.

grpdelay, phasez, impz, stepz, freqs, tf2zp, zp2tf, tf2ss, ss2tf,
bilinear, residuez and cheby2 were undefined, so a real MATLAB
script that designs a filter with butter/fir1/cheby1 and then
checks its group delay, phase, impulse/step response, analog
response, zero-pole form, state space, bilinear discretisation,
partial fractions or inverse-Chebyshev variant died at the first
such call.  Witnesses are hand-computed: a two-tap moving average
has group delay 1/2 and phase -w/2; a pure two-sample delay has
group delay 2; the one-pole filter 1/(1-0.5 z^-1) has impulse
response 0.5^k, step response 2-0.5^(k-1)... (2, 1.5, 1.75, ...)
and group delay 1 at w=0 (r/(1-r)); the analog 1/(s+1) at w=1 is
(1-j)/2; bilinear with 2*fs=1 maps 1/(s+1) to 0.5(1+z^-1);
3-0.5 z^-1 over 1-0.5 z^-1 is 1 + 2/(1-0.5 z^-1); a cheby2
lowpass has DC gain 1 and exactly -Rs dB at its stopband edge Wn.
"""
import cmath
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def col(e, name):
    return np.asarray(e[name]).ravel()


class TestGroupDelayPhase(unittest.TestCase):
    def test_moving_average_half_sample(self):
        e = env("[gd, w] = grpdelay([0.5 0.5], 1, 8);")
        self.assertTrue(np.allclose(col(e, "gd"), 0.5, atol=1e-12))
        self.assertTrue(np.allclose(col(e, "w"),
                                    np.pi * np.arange(8) / 8))
        self.assertEqual(np.asarray(e["gd"]).shape, (8, 1))

    def test_pure_delay_and_one_pole(self):
        e = env("gd = grpdelay([0 0 1], 1, [0 1 2]);"
                "gall = grpdelay(1, [1 -0.5], 4); g0 = gall(1);")
        self.assertTrue(np.allclose(col(e, "gd"), [2, 2, 2]))
        self.assertTrue(np.allclose(col(e, "g0"), [1.0]))

    def test_grpdelay_fs_form(self):
        e = env("[gd, f] = grpdelay([0.5 0.5], 1, 4, 1000);")
        self.assertTrue(np.allclose(col(e, "gd"), 0.5))
        self.assertTrue(np.allclose(col(e, "f"),
                                    [0, 125, 250, 375]))

    def test_phasez_unwrapped(self):
        e = env("[phi, w] = phasez([0 1], 1, [0 pi/2 pi]);"
                "p2 = phasez([0.5 0.5], 1, [0 pi/2]);")
        self.assertTrue(np.allclose(col(e, "phi"),
                                    [0, -np.pi / 2, -np.pi]))
        self.assertTrue(np.allclose(col(e, "p2"),
                                    [0, -np.pi / 4]))


class TestImpulseStep(unittest.TestCase):
    def test_impz_one_pole_and_fir_default(self):
        e = env("[h, t] = impz(1, [1 -0.5], 5);"
                "hf = impz([1 2 3], 1);")
        self.assertTrue(np.allclose(col(e, "h"),
                                    [1, 0.5, 0.25, 0.125, 0.0625]))
        self.assertTrue(np.allclose(col(e, "t"), [0, 1, 2, 3, 4]))
        self.assertTrue(np.allclose(col(e, "hf"), [1, 2, 3]))

    def test_impz_fs_and_default_decay(self):
        e = env("[h, t] = impz(1, [1 -0.5], 3, 10);"
                "hd = impz(1, [1 -0.5]);")
        self.assertTrue(np.allclose(col(e, "t"), [0, 0.1, 0.2]))
        hd = col(e, "hd")
        self.assertEqual(len(hd), 21)          # 0.5^20 < 1e-6
        self.assertAlmostEqual(hd[-1], 0.5 ** 20, places=15)

    def test_stepz(self):
        e = env("[s, t] = stepz(1, [1 -0.5], 4);"
                "sf = stepz([0.5 0.5], 1, 4);")
        self.assertTrue(np.allclose(col(e, "s"),
                                    [1, 1.5, 1.75, 1.875]))
        self.assertTrue(np.allclose(col(e, "sf"),
                                    [0.5, 1, 1, 1]))


class TestFreqs(unittest.TestCase):
    def test_analog_one_pole(self):
        e = env("[h, w] = freqs(1, [1 1], [0 1]);")
        h = col(e, "h")
        self.assertAlmostEqual(h[0], 1.0, places=12)
        self.assertAlmostEqual(h[1], (1 - 1j) / 2, places=12)
        self.assertTrue(np.allclose(col(e, "w"), [0, 1]))

    def test_freqs_n_logspace(self):
        e = env("[h, w] = freqs(1, [1 1], 3);")
        self.assertTrue(np.allclose(col(e, "w"), [0.1, 1, 10]))
        self.assertAlmostEqual(abs(col(e, "h")[1]),
                               1 / math.sqrt(2), places=12)


class TestConversions(unittest.TestCase):
    def test_tf2zp_zp2tf_roundtrip(self):
        e = env("[z, p, k] = tf2zp([2 0], [1 0.5]);"
                "[b, a] = zp2tf(z, p, k);"
                "[b2, a2] = zp2tf([], -1, 1);")
        self.assertTrue(np.allclose(col(e, "z"), [0]))
        self.assertTrue(np.allclose(col(e, "p"), [-0.5]))
        self.assertTrue(np.allclose(col(e, "k"), [2]))
        self.assertTrue(np.allclose(col(e, "b"), [2, 0]))
        self.assertTrue(np.allclose(col(e, "a"), [1, 0.5]))
        self.assertTrue(np.allclose(col(e, "b2"), [0, 1]))
        self.assertTrue(np.allclose(col(e, "a2"), [1, 1]))

    def test_tf2ss_ss2tf(self):
        e = env("[A, B, C, D] = tf2ss([1 0], [1 -0.5]);"
                "[b, a] = ss2tf(A, B, C, D);"
                "[b2, a2] = ss2tf(0.5, 1, 1, 0);")
        self.assertTrue(np.allclose(col(e, "A"), [0.5]))
        self.assertTrue(np.allclose(col(e, "B"), [1]))
        self.assertTrue(np.allclose(col(e, "C"), [0.5]))
        self.assertTrue(np.allclose(col(e, "D"), [1]))
        self.assertTrue(np.allclose(col(e, "b"), [1, 0]))
        self.assertTrue(np.allclose(col(e, "a"), [1, -0.5]))
        self.assertTrue(np.allclose(col(e, "b2"), [0, 1]))
        self.assertTrue(np.allclose(col(e, "a2"), [1, -0.5]))

    def test_bilinear_tf_and_zpk(self):
        e = env("[bd, ad] = bilinear(1, [1 1], 0.5);"
                "[zd, pd, kd] = bilinear([], -1, 1, 0.5);")
        self.assertTrue(np.allclose(col(e, "bd"), [0.5, 0.5]))
        self.assertTrue(np.allclose(col(e, "ad"), [1, 0]))
        self.assertTrue(np.allclose(col(e, "zd"), [-1]))
        self.assertTrue(np.allclose(col(e, "pd"), [0]))
        self.assertTrue(np.allclose(col(e, "kd"), [0.5]))

    def test_bilinear_prewarp_matches_at_fp(self):
        # analog 1/(s/wp + 1), wp = 2*pi*100; prewarped bilinear
        # must give |H| = 1/sqrt(2) exactly at f = 100 Hz
        e = env("wp = 200*pi;"
                "[bd, ad] = bilinear(wp, [1 wp], 1000, 100);")
        bd, ad = col(e, "bd"), col(e, "ad")
        w = 2 * math.pi * 100 / 1000
        h = (sum(c * cmath.exp(-1j * w * i)
                 for i, c in enumerate(bd))
             / sum(c * cmath.exp(-1j * w * i)
                   for i, c in enumerate(ad)))
        self.assertAlmostEqual(abs(h), 1 / math.sqrt(2), places=10)

    def test_residuez_and_inverse(self):
        e = env("[r, p, k] = residuez([3 -0.5], [1 -0.5]);"
                "[b, a] = residuez(r, p, k);"
                "[r2, p2, k2] = residuez(1, [1 -0.5]);")
        self.assertTrue(np.allclose(col(e, "r"), [2]))
        self.assertTrue(np.allclose(col(e, "p"), [0.5]))
        self.assertTrue(np.allclose(col(e, "k"), [1]))
        self.assertTrue(np.allclose(col(e, "b"), [3, -0.5]))
        self.assertTrue(np.allclose(col(e, "a"), [1, -0.5]))
        self.assertTrue(np.allclose(col(e, "r2"), [1]))
        self.assertEqual(np.asarray(e["k2"]).size, 0)


class TestCheby2(unittest.TestCase):
    def test_stopband_edge_exactly_minus_rs(self):
        e = env("[b, a] = cheby2(2, 20, 0.5);"
                "[z, p, k] = cheby2(2, 20, 0.5);")
        b, a = col(e, "b"), col(e, "a")
        self.assertAlmostEqual(sum(b) / sum(a), 1.0, places=12)
        w = np.pi / 2                       # Wn = 0.5 of Nyquist
        h = (sum(c * cmath.exp(-1j * w * i)
                 for i, c in enumerate(b))
             / sum(c * cmath.exp(-1j * w * i)
                   for i, c in enumerate(a)))
        self.assertAlmostEqual(20 * math.log10(abs(h)), -20.0,
                               places=8)
        self.assertEqual(len(col(e, "p")), 2)
        self.assertTrue(np.all(np.abs(col(e, "p")) < 1))

    def test_cheby2_analog_and_highpass(self):
        e = env("[b, a] = cheby2(2, 30, 10, 's');"
                "[bh, ah] = cheby2(2, 20, 0.5, 'high');")
        b, a = col(e, "b"), col(e, "a")
        # analog lowpass: DC gain b(end)/a(end) = 1
        self.assertAlmostEqual(b[-1] / a[-1], 1.0, places=10)
        bh, ah = col(e, "bh"), col(e, "ah")
        # digital highpass: gain 1 at Nyquist, -20 dB at Wn
        def mag(bb, aa, w):
            return abs(sum(c * cmath.exp(-1j * w * i)
                           for i, c in enumerate(bb))
                       / sum(c * cmath.exp(-1j * w * i)
                             for i, c in enumerate(aa)))
        self.assertAlmostEqual(mag(bh, ah, np.pi), 1.0, places=10)
        self.assertAlmostEqual(20 * math.log10(mag(bh, ah,
                                                   np.pi / 2)),
                               -20.0, places=8)


class TestErrors(unittest.TestCase):
    def test_bad_inputs_raise(self):
        for src in ("gd = grpdelay([1 1], [0 1], 8);",
                    "h = impz(1, [1 -0.5], 0);",
                    "[bd, ad] = bilinear(1, [1 1], -1);",
                    "[bd, ad] = bilinear(1, [1 1], 100, 60);",
                    "[b, a] = cheby2(2, -20, 0.5);",
                    "[b, a] = cheby2(2, 20, 1.5);",
                    "[z, p, k] = tf2zp([1 1], [0 1]);"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
