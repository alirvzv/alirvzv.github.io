#!/usr/bin/env python3
"""Guard for Plan-2 step 64: distortion measurements.

snr, thd, sinad, sfdr, toi and enbw were all undefined, so a
real MATLAB script measuring a weakly nonlinear system's
response to a sinusoid died at the first such call.  Definitions
and algorithms follow the MathWorks documentation: a modified
periodogram of the input length with a Kaiser window beta = 38,
the fundamental is the largest nonzero spectral component, its
frequency is the central moment of the adjacent monotonically
decreasing bins, harmonics sit at integer multiples, DC is
excluded, and the noise level is estimated from the median
power of the noise-only regions.  Witnesses are the worked
examples on the MathWorks pages themselves: thd of
2*cos(100 Hz) + 0.01*cos(200) + 0.005*cos(300) at Fs = 1000 is
-45.0515 dBc (pow2db((0.01^2+0.005^2)/2^2)), the sfdr spur of
amplitude 3.16e-4 beside a unit carrier is 70 dB down at twice
the carrier frequency, and enbw([1 2 1]) = 3*6/16 = 1.125 bins
by the documented sum(w.^2)/sum(w)^2 definition.  Two unit
tones with 0.01 third-order intermodulation products give
OIP3 = -3.0103 + (-3.0103 + 43.0103)/2 = 16.9897 dB.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def col(e, name):
    return np.asarray(e[name], dtype=float).ravel()


def scalar(e, name):
    return float(col(e, name)[0])


THD_SIG = ("Fs = 1000; t = 0:0.001:1-0.001;"
           "x = 2*cos(2*pi*100*t) + 0.01*cos(2*pi*200*t)"
           " + 0.005*cos(2*pi*300*t) + 0.0025*sin(2*pi*400*t);")


class TestThd(unittest.TestCase):
    def test_mathworks_example(self):
        e = env(THD_SIG + "r3 = thd(x, Fs, 3); r = thd(x, Fs);")
        self.assertAlmostEqual(scalar(e, "r3"), -45.0515, delta=1e-3)
        self.assertAlmostEqual(scalar(e, "r"), -44.8396, delta=1e-3)

    def test_harmonic_powers_and_freqs(self):
        e = env(THD_SIG + "[r, hp, hf] = thd(x, Fs, 3);")
        self.assertTrue(np.allclose(col(e, "hf"), [100, 200, 300],
                                    atol=0.5))
        self.assertTrue(np.allclose(
            col(e, "hp"),
            [10 * math.log10(2.0), 10 * math.log10(0.01 ** 2 / 2),
             10 * math.log10(0.005 ** 2 / 2)], atol=1e-3))

    def test_psd_and_power_forms(self):
        e = env(THD_SIG
                + "[pxx, f] = periodogram(x, rectwin(length(x)),"
                  " length(x), Fs);"
                  "rp = thd(pxx, f, 3, 'psd');"
                  "win = hamming(length(x));"
                  "[sxx, f2] = periodogram(x, win, length(x), Fs,"
                  " 'power');"
                  "rw = thd(sxx, f2, enbw(win, Fs), 7, 'power');")
        self.assertAlmostEqual(scalar(e, "rp"), -45.0515, delta=1e-3)
        self.assertAlmostEqual(scalar(e, "rw"), -44.8396, delta=0.05)


class TestSnrSinad(unittest.TestCase):
    def test_snr_two_signal_form(self):
        e = env("[r, npow] = snr([3 4], [1 0]);")
        self.assertAlmostEqual(scalar(e, "r"),
                               10 * math.log10(25.0), delta=1e-12)

    def test_sinad_harmonic_only(self):
        # fund power 1/2, harmonic power 0.4^2/2: ratio 0.5/0.08
        e = env("Fs = 10000; t = (0:9999)/Fs;"
                "x = cos(2*pi*1000*t) + 0.4*sin(2*pi*2000*t);"
                "[r, dp] = sinad(x, Fs); th = thd(x, Fs);"
                "sn = snr(x, Fs);")
        self.assertAlmostEqual(scalar(e, "r"),
                               10 * math.log10(0.5 / 0.08), delta=1e-3)
        self.assertAlmostEqual(scalar(e, "dp"), 0.08, delta=1e-6)
        self.assertAlmostEqual(scalar(e, "th"),
                               -10 * math.log10(0.5 / 0.08), delta=1e-3)
        # harmonics are excluded from the noise: no noise at all
        self.assertGreater(scalar(e, "sn"), 60.0)

    def test_snr_with_noise_matches_definition(self):
        # MathWorks example: fund power 1/2, harmonic 0.4, noise
        # variance 0.01, so SNR = 10*log10(0.5/0.01) = 16.9897 dB
        # and SINAD = 10*log10(0.5/(0.08+0.01)).
        e = env("rng(7); Fs = 48000; t = (0:47999)/Fs;"
                "x = cos(2*pi*1000*t) + 0.4*sin(2*pi*2000*t)"
                " + 0.1*randn(size(t));"
                "[sn, npow] = snr(x, Fs); si = sinad(x, Fs);")
        self.assertAlmostEqual(scalar(e, "sn"),
                               10 * math.log10(0.5 / 0.01), delta=0.5)
        self.assertAlmostEqual(scalar(e, "npow"), 0.01, delta=0.002)
        self.assertAlmostEqual(scalar(e, "si"),
                               10 * math.log10(0.5 / 0.09), delta=0.5)


class TestSfdrToiEnbw(unittest.TestCase):
    def test_sfdr_mathworks_example(self):
        e = env("deltat = 1e-8; t = 0:deltat:1e-6-deltat;"
                "x = cos(2*pi*10e6*t) + 3.16e-4*cos(2*pi*20e6*t);"
                "[r, sp, sf] = sfdr(x, 1/deltat);")
        self.assertAlmostEqual(scalar(e, "r"), 70.0, delta=1.0)
        self.assertAlmostEqual(scalar(e, "sf"), 20e6, delta=1e6)
        self.assertAlmostEqual(
            scalar(e, "sp"), 10 * math.log10(3.16e-4 ** 2 / 2),
            delta=1.0)

    def test_sfdr_min_spur_distance(self):
        # a close spur at 1100 Hz is ignored with msd = 200
        e = env("Fs = 10000; t = (0:9999)/Fs;"
                "x = cos(2*pi*1000*t) + 0.01*cos(2*pi*1100*t)"
                " + 0.001*cos(2*pi*3000*t);"
                "[r0, sp0, sf0] = sfdr(x, Fs);"
                "[r1, sp1, sf1] = sfdr(x, Fs, 200);")
        self.assertAlmostEqual(scalar(e, "sf0"), 1100, delta=5)
        self.assertAlmostEqual(scalar(e, "r0"), 40.0, delta=0.5)
        self.assertAlmostEqual(scalar(e, "sf1"), 3000, delta=5)
        self.assertAlmostEqual(scalar(e, "r1"), 60.0, delta=0.5)

    def test_toi_two_tone(self):
        e = env("Fs = 10000; t = (0:9999)/Fs;"
                "x = cos(2*pi*1000*t) + cos(2*pi*1100*t)"
                " + 0.01*cos(2*pi*900*t) + 0.01*cos(2*pi*1200*t);"
                "[oip3, fp, ff, ip, imf] = toi(x, Fs);")
        self.assertAlmostEqual(scalar(e, "oip3"), 16.9897, delta=0.05)
        self.assertTrue(np.allclose(col(e, "ff"), [1000, 1100],
                                    atol=2))
        self.assertTrue(np.allclose(col(e, "fp"),
                                    [-3.0103, -3.0103], atol=0.01))
        self.assertTrue(np.allclose(col(e, "imf"), [900, 1200],
                                    atol=2))
        self.assertTrue(np.allclose(col(e, "ip"),
                                    [-43.0103, -43.0103], atol=0.01))

    def test_enbw_exact(self):
        e = env("a = enbw([1 2 1]); b = enbw([1 1 1 1], 100);"
                "c = enbw(rectwin(100)); d = enbw(hann(10000));")
        self.assertEqual(scalar(e, "a"), 1.125)
        self.assertEqual(scalar(e, "b"), 25.0)
        self.assertEqual(scalar(e, "c"), 1.0)
        self.assertAlmostEqual(scalar(e, "d"), 1.5, delta=0.01)

    def test_errors(self):
        with self.assertRaises(EvalError):
            env("r = thd([1 2 3], -1000);")
        with self.assertRaises(EvalError):
            env("r = enbw([1 -1]);")
        with self.assertRaises(EvalError):
            env("r = snr([1 2], [1 2 3]);")


if __name__ == "__main__":
    unittest.main()
