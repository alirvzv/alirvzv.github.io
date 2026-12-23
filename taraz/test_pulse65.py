#!/usr/bin/env python3
"""Guard for Plan-2 step 65: bilevel pulse measurements.

statelevels, midcross, risetime, falltime, slewrate,
pulsewidth, pulseperiod, pulsesep and dutycycle were all
undefined, so a real MATLAB script measuring a clock or PWM
waveform died at the first call.  Definitions follow the
MathWorks documentation: state levels come from the histogram
method (100 bins by default, mode or mean of the two
subhistograms), a transition is a region crossing both state
boundaries (Tolerance percent, default 2, around each state
level), reference-level instants are linearly interpolated
between samples, rise/fall time spans the 10% to 90% reference
levels by default, slew rate is the slope between those
levels, and pulse width / period / separation / duty cycle are
measured between mid-reference (50% by default) instants.

Witnesses are hand-computed on a trapezoidal wave between
levels 0 and 5 sampled once per second: rising mid-crossings
at 4.5 and 18.5, falling at 11.5 and 25.5, so width 7,
period 14, separation 7 and duty 1/2; the 10% and 90%
levels 0.5 and 4.5 are crossed 4 s apart on each edge, so
rise and fall times are 4 and slew rates +1 and -1.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def col(e, name):
    return np.asarray(e[name], dtype=float).ravel()


def scalar(e, name):
    return float(col(e, name)[0])


WAVE = ("x = [0 0 0 1 2 3 4 5 5 5 4 3 2 1 0 0 "
        "0 1 2 3 4 5 5 5 4 3 2 1 0 0];")
SL = "'StateLevels', [0 5]"


class TestStateLevels(unittest.TestCase):
    def test_mode_and_histogram(self):
        e = env(WAVE + "[lv, h, bl] = statelevels(x);")
        # 100 bins over [0, 5]: width 0.05, modal bin centres
        # 0.025 and 4.975.
        self.assertTrue(np.allclose(col(e, "lv"), [0.025, 4.975],
                                    atol=1e-12))
        self.assertEqual(len(col(e, "h")), 100)
        self.assertEqual(int(np.sum(col(e, "h"))), 30)
        self.assertAlmostEqual(col(e, "bl")[0], 0.025, delta=1e-12)
        self.assertAlmostEqual(col(e, "bl")[-1], 4.975, delta=1e-12)

    def test_mean_method_and_bounds(self):
        e = env("lv = statelevels([0 0 0 5 5], 100, 'mean');"
                "lv2 = statelevels([1 1 1 3 3], 10, 'mode', [0 4]);")
        self.assertTrue(np.allclose(col(e, "lv"), [0.0, 5.0],
                                    atol=1e-12))
        # 10 bins over [0, 4]: width 0.4, centres 1.0 and 3.0.
        self.assertTrue(np.allclose(col(e, "lv2"), [1.0, 3.0],
                                    atol=1e-12))


class TestTransitions(unittest.TestCase):
    def test_midcross(self):
        e = env(WAVE + f"[c, ml] = midcross(x, {SL});")
        self.assertTrue(np.allclose(
            col(e, "c"), [4.5, 11.5, 18.5, 25.5], atol=1e-12))
        self.assertAlmostEqual(scalar(e, "ml"), 2.5, delta=1e-12)

    def test_rise_fall_slew(self):
        e = env(WAVE + f"[r, lt, ut, ll, ul] = risetime(x, {SL});"
                f"f = falltime(x, {SL}); s = slewrate(x, {SL});")
        self.assertTrue(np.allclose(col(e, "r"), [4.0, 4.0],
                                    atol=1e-12))
        self.assertTrue(np.allclose(col(e, "lt"), [2.5, 16.5],
                                    atol=1e-12))
        self.assertTrue(np.allclose(col(e, "ut"), [6.5, 20.5],
                                    atol=1e-12))
        self.assertAlmostEqual(scalar(e, "ll"), 0.5, delta=1e-12)
        self.assertAlmostEqual(scalar(e, "ul"), 4.5, delta=1e-12)
        self.assertTrue(np.allclose(col(e, "f"), [4.0, 4.0],
                                    atol=1e-12))
        self.assertTrue(np.allclose(col(e, "s"),
                                    [1.0, -1.0, 1.0, -1.0],
                                    atol=1e-12))

    def test_percent_reference_levels(self):
        e = env(WAVE + "r = risetime(x, 'StateLevels', [0 5], "
                "'PercentReferenceLevels', [20 80]);"
                "[c, ml] = midcross(x, 'StateLevels', [0 5], "
                "'MidPercentReferenceLevel', 60);")
        # 20% = 1 crossed at t=3, 80% = 4 at t=6.
        self.assertTrue(np.allclose(col(e, "r"), [3.0, 3.0],
                                    atol=1e-12))
        self.assertAlmostEqual(scalar(e, "ml"), 3.0, delta=1e-12)
        self.assertTrue(np.allclose(
            col(e, "c"), [5.0, 11.0, 19.0, 25.0], atol=1e-12))

    def test_sample_rate_and_time_vector(self):
        e = env(WAVE + f"w = pulsewidth(x, 2, {SL});"
                f"t = (0:29) * 0.5; w2 = pulsewidth(x, t, {SL});")
        self.assertTrue(np.allclose(col(e, "w"), [3.5, 3.5],
                                    atol=1e-12))
        self.assertTrue(np.allclose(col(e, "w2"), [3.5, 3.5],
                                    atol=1e-12))

    def test_tolerance_rejects_partial_excursion(self):
        # The dip to 2 crosses the mid level but never reaches
        # the low-state boundary, so it is not a new transition.
        e = env("c = midcross([0 0 5 2 5 5 0 0], "
                "'StateLevels', [0 5]);"
                "c2 = midcross([0 0 2.5 2.5], 'StateLevels', [0 5]);")
        self.assertEqual(len(col(e, "c")), 2)
        self.assertEqual(len(col(e, "c2")), 0)


class TestPulses(unittest.TestCase):
    def test_width_period_sep_duty(self):
        e = env(WAVE + f"[w, ic, fc, ml] = pulsewidth(x, {SL});"
                f"[p, ic2, fc2, nc, ml2] = pulseperiod(x, {SL});"
                f"s = pulsesep(x, {SL}); d = dutycycle(x, {SL});")
        self.assertTrue(np.allclose(col(e, "w"), [7.0, 7.0],
                                    atol=1e-12))
        self.assertTrue(np.allclose(col(e, "ic"), [4.5, 18.5],
                                    atol=1e-12))
        self.assertTrue(np.allclose(col(e, "fc"), [11.5, 25.5],
                                    atol=1e-12))
        self.assertAlmostEqual(scalar(e, "ml"), 2.5, delta=1e-12)
        # Only the first pulse has a following pulse.
        self.assertTrue(np.allclose(col(e, "p"), [14.0], atol=1e-12))
        self.assertTrue(np.allclose(col(e, "nc"), [18.5], atol=1e-12))
        self.assertTrue(np.allclose(col(e, "s"), [7.0], atol=1e-12))
        self.assertTrue(np.allclose(col(e, "d"), [7.0 / 14.0],
                                    atol=1e-12))

    def test_negative_polarity(self):
        e = env(WAVE + "w = pulsewidth(x, 'StateLevels', [0 5], "
                "'Polarity', 'negative');"
                "d = dutycycle(x, 'StateLevels', [0 5], "
                "'Polarity', 'negative');")
        # The one complete low pulse runs 11.5 to 18.5.
        self.assertTrue(np.allclose(col(e, "w"), [7.0], atol=1e-12))
        self.assertTrue(np.allclose(col(e, "d"), [7.0 / 14.0],
                                    atol=1e-12))

    def test_auto_state_levels(self):
        e = env(WAVE + "w = pulsewidth(x);")
        self.assertEqual(len(col(e, "w")), 2)
        self.assertTrue(np.allclose(col(e, "w"), [7.0, 7.0],
                                    atol=0.1))

    def test_errors(self):
        with self.assertRaises(EvalError):
            env(WAVE + "w = pulsewidth(x, 'Bogus', 1);")
        with self.assertRaises(EvalError):
            env(WAVE + "w = pulsewidth(x, 'Polarity', 'sideways');")
        with self.assertRaises(EvalError):
            env("lv = statelevels([1 1 1]);")


if __name__ == "__main__":
    unittest.main()
