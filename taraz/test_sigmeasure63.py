#!/usr/bin/env python3
"""Guard for Plan-2 step 63: signal measurements.

rssq, rms, peak2peak, peak2rms, bandpower, obw, powerbw,
meanfreq and medfreq were all undefined, so a real MATLAB
script measuring a signal's level or spectrum died at the
first such call.  Definitions and algorithms follow the
MathWorks documentation (bandpower: Hamming periodogram of
length(x); obw/powerbw/meanfreq/medfreq: rectangular
periodogram of length(x), no Fs = rad/sample).  Witnesses are
hand-computed: rssq([3 4]) = 5, rms([3 4]) = sqrt(12.5),
peak2peak = 7, peak2rms of a square wave = 1 and of a sine
sqrt(2); for the PSD [0 1 2 1 0] on f = 0:4 the mean
frequency is exactly 2, the median frequency 1.5 (cumulative
[0 1 3 4 4], half power 2 crossed halfway between f=1 and
f=2), bandpower 4, the 50% occupied bandwidth [1, 2] with
power 2, and the 3-dB bandwidth 2*(3-1.00237...) wide around
the peak; a bin-centred cosine has bandpower exactly 0.5 in
any band containing its line and mean/med frequency at the
line.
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


PSD = "pxx = [0;1;2;1;0]; f = [0;1;2;3;4];"
TONE = "t = 0:999; x = cos(2*pi*0.1*t);"


class TestReductions(unittest.TestCase):
    def test_rssq_rms_exact(self):
        e = env("a = rssq([3 4]); b = rms([3 4]);"
                "c = rssq([3 4; 0 0], 1); d = rssq([3 4], 'all');"
                "g = rssq([3+4i 0]);")
        self.assertEqual(scalar(e, "a"), 5.0)
        self.assertAlmostEqual(scalar(e, "b"), math.sqrt(12.5),
                               delta=1e-12)
        self.assertTrue(np.allclose(col(e, "c"), [3, 4]))
        self.assertEqual(scalar(e, "d"), 5.0)
        self.assertEqual(scalar(e, "g"), 5.0)

    def test_peak_family(self):
        e = env("a = peak2peak([1 5 -2]);"
                "b = peak2rms([1 -1 1 -1]);"
                "t = 0:999; c = peak2rms(cos(2*pi*0.1*t));"
                "d = peak2peak([1 5; -2 3], 1);")
        self.assertEqual(scalar(e, "a"), 7.0)
        self.assertEqual(scalar(e, "b"), 1.0)
        self.assertAlmostEqual(scalar(e, "c"), math.sqrt(2),
                               delta=1e-9)
        self.assertTrue(np.allclose(col(e, "d"), [3, 2]))

    def test_omitnan(self):
        e = env("a = rssq([3 NaN 4], 'omitnan');"
                "b = rms([1 NaN -1], 'omitnan');"
                "c = peak2peak([1 NaN 5], 'omitnan');"
                "d = rssq([3 NaN 4]);")
        self.assertEqual(scalar(e, "a"), 5.0)
        self.assertEqual(scalar(e, "b"), 1.0)
        self.assertEqual(scalar(e, "c"), 4.0)
        self.assertTrue(math.isnan(scalar(e, "d")))


class TestBandpower(unittest.TestCase):
    def test_time_domain(self):
        e = env("a = bandpower([1 -1 1 -1]);"
                "b = bandpower([1 2; 3 4]);")
        self.assertEqual(scalar(e, "a"), 1.0)
        self.assertTrue(np.allclose(col(e, "b"), [5, 10]))

    def test_psd_form(self):
        e = env(PSD + "a = bandpower(pxx, f, 'psd');"
                "b = bandpower(pxx, f, [1 3], 'psd');"
                "c = bandpower(pxx, f, [0 1; 3 4], 'psd');")
        self.assertEqual(scalar(e, "a"), 4.0)
        self.assertEqual(scalar(e, "b"), 4.0)
        self.assertTrue(np.allclose(col(e, "c"), [1, 1]))

    def test_signal_band(self):
        e = env(TONE + "a = bandpower(x, 1, [0 0.5]);"
                "b = bandpower(x, 1, [0.05 0.15]);"
                "c = bandpower(x, 1, [0.2 0.3]);")
        # Hamming-weighted mean square: 0.5 up to the window's
        # own ripple (1.7e-9 here), as in MATLAB's algorithm
        self.assertAlmostEqual(scalar(e, "a"), 0.5, delta=1e-7)
        self.assertAlmostEqual(scalar(e, "b"), 0.5, delta=1e-6)
        self.assertLess(scalar(e, "c"), 1e-6)


class TestSpectralMeasures(unittest.TestCase):
    def test_psd_mean_med(self):
        e = env(PSD + "[a, pa] = meanfreq(pxx, f);"
                "[b, pb] = medfreq(pxx, f);")
        self.assertEqual(scalar(e, "a"), 2.0)
        self.assertEqual(scalar(e, "pa"), 4.0)
        self.assertEqual(scalar(e, "b"), 1.5)
        self.assertEqual(scalar(e, "pb"), 4.0)

    def test_psd_obw_powerbw(self):
        e = env(PSD + "[bw, lo, hi, p] = obw(pxx, f, [0 4], 50);"
                "[bw2, lo2, hi2, p2] = powerbw(pxx, f);")
        self.assertEqual(scalar(e, "bw"), 1.0)
        self.assertEqual(scalar(e, "lo"), 1.0)
        self.assertEqual(scalar(e, "hi"), 2.0)
        self.assertEqual(scalar(e, "p"), 2.0)
        level = 2 * 10 ** (-0.3)
        self.assertAlmostEqual(scalar(e, "lo2"), 1 + (level - 1),
                               delta=1e-12)
        self.assertAlmostEqual(scalar(e, "hi2"), 3 - (level - 1),
                               delta=1e-12)
        self.assertAlmostEqual(scalar(e, "bw2"),
                               2 - 2 * (level - 1), delta=1e-12)
        self.assertEqual(scalar(e, "p2"), 2.0)

    def test_rbw_form(self):
        # sxx = pxx * rbw with rbw = 2 gives the same obw/power
        e = env(PSD + "[bw, lo, hi, p] = obw(2*pxx, f, 2, [0 4], 50);"
                "[mf, mp] = meanfreq(2*pxx, f, 2);")
        self.assertEqual(scalar(e, "bw"), 1.0)
        self.assertEqual(scalar(e, "p"), 2.0)
        self.assertEqual(scalar(e, "mf"), 2.0)
        self.assertEqual(scalar(e, "mp"), 4.0)

    def test_tone_signal(self):
        e = env(TONE + "a = meanfreq(x, 1); b = medfreq(x, 1);"
                "c = meanfreq(x); [bw, lo, hi, p] = obw(x, 1);"
                "[bw2, lo2, hi2] = powerbw(x, 1);")
        self.assertAlmostEqual(scalar(e, "a"), 0.1, delta=1e-9)
        self.assertAlmostEqual(scalar(e, "b"), 0.1, delta=1e-3)
        self.assertAlmostEqual(scalar(e, "c"), 0.2 * math.pi,
                               delta=1e-8)
        self.assertLess(scalar(e, "bw"), 0.01)
        self.assertAlmostEqual(scalar(e, "p"), 0.495, delta=1e-9)
        self.assertLess(scalar(e, "bw2"), 0.01)
        self.assertLess(scalar(e, "lo2"), 0.1)
        self.assertGreater(scalar(e, "hi2"), 0.1)

    def test_multichannel_and_errors(self):
        e = env("t = (0:999)'; x = [cos(2*pi*0.1*t) "
                "cos(2*pi*0.2*t)]; a = meanfreq(x, 1);"
                "b = bandpower(x);")
        self.assertTrue(np.allclose(col(e, "a"), [0.1, 0.2],
                                    atol=1e-9))
        self.assertTrue(np.allclose(col(e, "b"), [0.5, 0.5],
                                    atol=1e-12))
        with self.assertRaises(EvalError):
            env(PSD + "y = obw(-pxx, f);")
        with self.assertRaises(EvalError):
            env("y = obw([1 -1], -1);")
        with self.assertRaises(EvalError):
            env(PSD + "y = obw(pxx, f, [0 4], 150);")


if __name__ == "__main__":
    unittest.main()
