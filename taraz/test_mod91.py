#!/usr/bin/env python3
"""Guard for Plan-2 step 91: analog passband modulation.

ammod, amdemod, ssbmod, ssbdemod, fmmod, fmdemod, pmmod
and pmdemod were all undefined, so a real MATLAB script
running the documented analog modulation workflow (the
MathWorks examples modulate a sine, optionally add noise,
and demodulate it back) died at the first call although
hilbert, butter and filtfilt existed.

Witnesses are hand-computed from the documented
definitions.  With Fc = 25 and Fs = 100 the carrier
samples are cos(2*pi*25*n/100) = [1 0 -1 0 1], so a unit
message amplitude-modulates to exactly that, a carrier
amplitude of 3 with a zero message gives three times
that, and an initial phase of pi/2 gives [0 -1 0 1 0].
ssbmod keeps the lower sideband (MathWorks' documented
x.*cos + imag(hilbert(x)).*sin removes the upper), so a
5 Hz cosine on a 25 Hz carrier becomes a pure 20 Hz
cosine.  fmmod integrates the message with cumsum, so a
zero message is the bare carrier and a constant message
of 1 with freqdev = 10 advances the phase by
2*pi*(25*n + 10*(n+1))/100 at sample n.  pmmod with a
unit message and phasedev = pi/2 shifts the carrier by a
quarter cycle.  Each demodulator inverts its modulator:
amdemod/ssbdemod multiply by the carrier, lowpass with
the documented butter(5, Fc*2/Fs) through filtfilt and
double (the product detector's 1/2), and fmdemod/pmdemod
read the analytic-signal phase.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestAmmod(unittest.TestCase):
    def test_unit_message_is_carrier(self):
        e = env("y = ammod(ones(5,1), 25, 100)")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [1, 0, -1, 0, 1],
            atol=1e-14)

    def test_carrier_amplitude_and_phase(self):
        e = env("a = ammod(zeros(5,1), 25, 100, 0, 3); "
                "b = ammod(ones(5,1), 25, 100, pi/2); "
                "c = ammod(ones(1,5), 25, 100)")
        np.testing.assert_allclose(
            arr(e, "a").ravel(), [3, 0, -3, 0, 3],
            atol=1e-14)
        np.testing.assert_allclose(
            arr(e, "b").ravel(), [0, -1, 0, 1, 0],
            atol=1e-14)
        # a row message stays a row
        self.assertEqual(arr(e, "c").shape, (1, 5))
        np.testing.assert_allclose(
            arr(e, "c").ravel(), [1, 0, -1, 0, 1],
            atol=1e-14)

    def test_multichannel_columns(self):
        e = env("y = ammod([ones(5,1) 2*ones(5,1)], "
                "25, 100)")
        np.testing.assert_allclose(
            arr(e, "y")[:, 1], [2, 0, -2, 0, 2],
            atol=1e-14)

    def test_bad_rates_rejected(self):
        with self.assertRaises(EvalError):
            env("y = ammod(ones(5,1), 60, 100)")
        with self.assertRaises(EvalError):
            env("y = ammod(ones(5,1), -25, 100)")


class TestSsbmod(unittest.TestCase):
    def test_lower_sideband_tone(self):
        # 5 Hz cosine, 25 Hz carrier, 100 samples at
        # Fs = 100: integer cycles, so the Hilbert
        # transform is exact and only 25 - 5 = 20 Hz
        # remains.
        e = env("t = (0:99)'/100; "
                "x = cos(2*pi*5*t); "
                "y = ssbmod(x, 25, 100); "
                "r = cos(2*pi*20*t)")
        np.testing.assert_allclose(
            arr(e, "y"), arr(e, "r"), atol=1e-12)

    def test_zero_message(self):
        e = env("y = ssbmod(zeros(8,1), 25, 100)")
        np.testing.assert_allclose(
            arr(e, "y"), np.zeros((8, 1)), atol=1e-14)


class TestFmPmMod(unittest.TestCase):
    def test_fm_zero_message_is_carrier(self):
        e = env("y = fmmod(zeros(5,1), 25, 100, 10)")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [1, 0, -1, 0, 1],
            atol=1e-14)

    def test_fm_constant_message_phase(self):
        e = env("y = fmmod(ones(5,1), 25, 100, 10)")
        want = [math.cos(2 * math.pi
                         * (25 * n + 10 * (n + 1)) / 100)
                for n in range(5)]
        np.testing.assert_allclose(
            arr(e, "y").ravel(), want, atol=1e-14)

    def test_pm_quarter_cycle_shift(self):
        e = env("y = pmmod(ones(5,1), 25, 100, pi/2); "
                "z = pmmod(zeros(5,1), 25, 100, pi/2, "
                "pi/2)")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [0, -1, 0, 1, 0],
            atol=1e-14)
        np.testing.assert_allclose(
            arr(e, "z").ravel(), [0, -1, 0, 1, 0],
            atol=1e-14)

    def test_bad_deviation_rejected(self):
        with self.assertRaises(EvalError):
            env("y = fmmod(ones(5,1), 25, 100, 25)")
        with self.assertRaises(EvalError):
            env("y = pmmod(ones(5,1), 25, 100, 0)")


class TestDemodRoundTrips(unittest.TestCase):
    def test_am_round_trip(self):
        e = env("Fs = 1000; t = (0:999)'/Fs; "
                "x = sin(2*pi*5*t); "
                "y = ammod(x, 100, Fs); "
                "z = amdemod(y, 100, Fs); "
                "err = max(abs(z(201:800) - x(201:800)))")
        self.assertLess(float(arr(e, "err")), 0.02)

    def test_am_transmitted_carrier_round_trip(self):
        e = env("Fs = 1000; t = (0:999)'/Fs; "
                "x = sin(2*pi*5*t); "
                "y = ammod(x, 100, Fs, 0, 2); "
                "z = amdemod(y, 100, Fs, 0, 2); "
                "err = max(abs(z(201:800) - x(201:800)))")
        self.assertLess(float(arr(e, "err")), 0.02)

    def test_am_custom_filter(self):
        # the documented [num, den] form: a sharper
        # butter(10, ...) as in the MathWorks example
        e = env("Fs = 1000; t = (0:999)'/Fs; "
                "x = sin(2*pi*5*t); "
                "[num, den] = butter(10, 200/Fs); "
                "y = ammod(x, 100, Fs); "
                "z = amdemod(y, 100, Fs, 0, 0, num, den); "
                "err = max(abs(z(201:800) - x(201:800)))")
        self.assertLess(float(arr(e, "err")), 0.02)

    def test_ssb_round_trip(self):
        e = env("Fs = 1000; t = (0:999)'/Fs; "
                "x = cos(2*pi*5*t); "
                "y = ssbmod(x, 100, Fs); "
                "z = ssbdemod(y, 100, Fs); "
                "err = max(abs(z(201:800) - x(201:800)))")
        self.assertLess(float(arr(e, "err")), 0.02)

    def test_fm_constant_message_round_trip(self):
        # x = 0.5, freqdev = 5 on Fc = 10 shifts the
        # tone to 12.5 Hz; 200 samples at Fs = 100 hold
        # exactly 25 cycles, so the analytic phase is
        # exact and fmdemod returns 0.5 throughout.
        e = env("y = fmmod(0.5*ones(200,1), 10, 100, 5); "
                "z = fmdemod(y, 10, 100, 5)")
        np.testing.assert_allclose(
            arr(e, "z"), 0.5 * np.ones((200, 1)),
            atol=1e-9)

    def test_fm_sine_round_trip(self):
        e = env("Fs = 1000; t = (0:1999)'/Fs; "
                "x = sin(2*pi*2*t); "
                "y = fmmod(x, 100, Fs, 25); "
                "z = fmdemod(y, 100, Fs, 25); "
                "err = max(abs(z(401:1600) - x(401:1600)))")
        self.assertLess(float(arr(e, "err")), 0.05)

    def test_pm_round_trip(self):
        # the MathWorks example shape: Fs = 100,
        # Fc = 10, phasedev = pi/2, two-tone message
        e = env("Fs = 100; t = (0:201)'/Fs; "
                "x = sin(2*pi*t) + sin(4*pi*t); "
                "y = pmmod(x, 10, Fs, pi/2); "
                "z = pmdemod(y, 10, Fs, pi/2); "
                "err = max(abs(z(41:162) - x(41:162)))")
        self.assertLess(float(arr(e, "err")), 0.05)

    def test_pm_constant_message(self):
        e = env("y = pmmod(ones(200,1), 10, 100, pi/2); "
                "z = pmdemod(y, 10, 100, pi/2)")
        np.testing.assert_allclose(
            arr(e, "z"), np.ones((200, 1)), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
