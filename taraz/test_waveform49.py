#!/usr/bin/env python3
"""Guard for Plan-2 step 49: waveform generation, sample-rate
change and zero-phase / 2-D filtering.

Differential probing against MathWorks' documented forms found
chirp, square, sawtooth, gauspuls, rectpuls, tripuls, pulstran,
upsample, downsample, resample, filtfilt and filter2 all
undefined, so a real MATLAB script synthesising a test signal,
changing its sample rate, or zero-phase filtering it died at the
first call.  Witnesses are the documented definitions: square
and sawtooth have period 2*pi (duty cycle / rise width as a
fraction of the period), chirp sweeps f0 at t=0 to f1 at t=t1
(linear / quadratic / logarithmic, phase offset in degrees),
gauspuls is exp(-a t^2) cos(2 pi fc t) with
a = (pi fc bw)^2/(4 ln 2) plus its quadrature and envelope and
'cutoff' time, rectpuls/tripuls are the unit rectangle/triangle
of width w (tripuls peak skewed to s*w/2), pulstran sums delayed
scaled copies of a named/handle/sampled pulse, upsample inserts
n-1 zeros (phase offset) and downsample keeps every nth sample,
resample changes rate by p/q behind an anti-aliasing FIR,
filtfilt filters forward and backward so phase cancels and DC
passes, and filter2 is 2-D correlation (conv2 with the kernel
rotated 180 degrees).  Expected numbers are hand-computed from
those definitions.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def val(src, name="x"):
    return run_source(src).env[name]


def env(src):
    return run_source(src).env


class TestSquareSawtooth(unittest.TestCase):
    def test_square_period_and_duty(self):
        self.assertTrue(np.array_equal(
            val("x = square([0 pi/2 pi 3*pi/2 2*pi -pi/2]);"),
            [[1.0, 1, -1, -1, 1, -1]]))
        # duty 25: positive for the first quarter period only
        self.assertTrue(np.array_equal(
            val("x = square([0 pi/2 pi], 25);"),
            [[1.0, -1, -1]]))
        self.assertTrue(np.array_equal(
            val("x = square([0 1 2], 0);"), [[-1.0, -1, -1]]))
        self.assertTrue(np.array_equal(
            val("x = square([0 1 2], 100);"), [[1.0, 1, 1]]))

    def test_sawtooth_period_and_width(self):
        self.assertTrue(np.allclose(
            val("x = sawtooth([0 pi 2*pi]);"), [[-1.0, 0, -1]]))
        # width 1/2: rise -1 to 1 over [0, pi], fall back by 2 pi
        self.assertTrue(np.allclose(
            val("x = sawtooth([0 pi/2 pi 3*pi/2 2*pi], 0.5);"),
            [[-1.0, 0, 1, 0, -1]]))
        # shape preserved
        e = env("x = sawtooth([0 pi; 2*pi 3*pi]);")
        self.assertEqual(e["x"].shape, (2, 2))
        self.assertTrue(np.allclose(e["x"], [[-1, 0], [-1, 0]]))

    def test_errors(self):
        with self.assertRaises(EvalError):
            run_source("x = square([0 1], 101);")
        with self.assertRaises(EvalError):
            run_source("x = sawtooth([0 1], 1.5);")


class TestChirp(unittest.TestCase):
    def test_linear(self):
        # phase 2 pi * 5 t^2: t=0 -> 1, t=1/2 -> cos(2.5 pi)=0,
        # t=1 -> cos(10 pi)=1
        self.assertTrue(np.allclose(
            val("x = chirp([0 0.5 1], 0, 1, 10);"),
            [[1.0, 0, 1]], atol=1e-12))
        # defaults f0=0, t1=1, f1=100: phase 2 pi * 50 t^2,
        # t=0.1 -> cos(pi) = -1
        self.assertTrue(np.allclose(
            val("x = chirp([0 0.1]);"), [[1.0, -1]], atol=1e-12))
        # phase offset in degrees
        self.assertTrue(np.allclose(
            val("x = chirp(0, 0, 1, 10, 'linear', 90);"),
            [[0.0]], atol=1e-12))

    def test_quadratic_and_logarithmic(self):
        # quadratic f0=0 f1=3 t1=1: phase 2 pi t^3
        self.assertTrue(np.allclose(
            val("x = chirp([0.5 1], 0, 1, 3, 'quadratic');"),
            [[math.cos(math.pi / 4), 1.0]], atol=1e-12))
        # logarithmic: phase 2 pi f0 t1/ln(f1/f0) ((f1/f0)^(t/t1)-1)
        t = 0.5
        phase = 2 * math.pi * 10 / math.log(10) * (10 ** t - 1)
        self.assertTrue(np.allclose(
            val("x = chirp(0.5, 10, 1, 100, 'logarithmic');"),
            [[math.cos(phase)]], atol=1e-12))
        with self.assertRaises(EvalError):
            run_source("x = chirp(0.5, 0, 1, 100, 'logarithmic');")
        with self.assertRaises(EvalError):
            run_source("x = chirp(0.5, 0, 1, 100, 'bogus');")


class TestPulses(unittest.TestCase):
    def test_gauspuls(self):
        e = env("[yi, yq, ye] = gauspuls(0, 1000, 0.5);")
        self.assertTrue(np.allclose(
            [e["yi"][0, 0], e["yq"][0, 0], e["ye"][0, 0]],
            [1.0, 0, 1]))
        # envelope exp(-a t^2), a = (pi fc bw)^2/(4 ln 2);
        # yi^2 + yq^2 = ye^2 at every t
        e = env("t = -0.002:0.0005:0.002; "
                "[yi, yq, ye] = gauspuls(t, 1000, 0.5);")
        self.assertTrue(np.allclose(
            e["yi"] ** 2 + e["yq"] ** 2, e["ye"] ** 2,
            atol=1e-14))
        a = (math.pi * 1000 * 0.5) ** 2 / (4 * math.log(2))
        self.assertTrue(np.allclose(
            e["ye"][0, 0], math.exp(-a * 0.002 ** 2)))
        # cutoff: envelope there is bwr dB below the peak
        e = env("tc = gauspuls('cutoff', 1000, 0.5, -40); "
                "[yi, yq, ye] = gauspuls(tc, 1000, 0.5);")
        self.assertAlmostEqual(float(e["ye"][0, 0]), 0.01,
                               places=12)
        with self.assertRaises(EvalError):
            run_source("x = gauspuls(0, 1000, 0);")

    def test_rect_and_tri(self):
        self.assertTrue(np.array_equal(
            val("x = rectpuls([-1 -0.25 0 0.25 1]);"),
            [[0.0, 1, 1, 1, 0]]))
        self.assertTrue(np.array_equal(
            val("x = rectpuls([-1.5 -0.5 0.5 1.5], 2);"),
            [[0.0, 1, 1, 0]]))
        self.assertTrue(np.allclose(
            val("x = tripuls([-1 -0.25 0 0.25 1]);"),
            [[0.0, 0.5, 1, 0.5, 0]]))
        # width 2, skew 1/2: peak at t = 0.5, zero at +-1;
        # t=0 on the rising edge (0+1)/1.5 = 2/3,
        # t=0.75 on the falling edge (1-0.75)/0.5 = 0.5
        self.assertTrue(np.allclose(
            val("x = tripuls([-1 0 0.5 0.75 1], 2, 0.5);"),
            [[0.0, 2 / 3, 1, 0.5, 0]]))
        with self.assertRaises(EvalError):
            run_source("x = tripuls(0, 1, 1);")
        with self.assertRaises(EvalError):
            run_source("x = rectpuls(0, 0);")

    def test_pulstran(self):
        # two rectangles width 0.4 at delays 0 (amp 1), 1 (amp 2)
        self.assertTrue(np.allclose(
            val("x = pulstran([0 0.5 1 1.1], [0 1; 1 2], "
                "'rectpuls', 0.4);"),
            [[1.0, 0, 2, 2]]))
        # function handle, amplitudes 1 and -1
        e = env("x = pulstran([0 1], [0 1; 1 -1], "
                "@(t) exp(-t.^2));")
        self.assertTrue(np.allclose(
            e["x"], [[1 - math.exp(-1), math.exp(-1) - 1]]))
        # sampled pulse p at fs=10, delay 0.1 (vector d is
        # delays at unit amplitude), peak lands at t=0.2
        self.assertTrue(np.allclose(
            val("x = pulstran([0 0.1 0.2 0.3], 0.1, "
                "[0 1 0], 10);"),
            [[0.0, 0, 1, 0]]))
        with self.assertRaises(EvalError):
            run_source("x = pulstran([0 1], [0 1], 'bogus');")


class TestRateChange(unittest.TestCase):
    def test_upsample_downsample(self):
        self.assertTrue(np.array_equal(
            val("x = upsample([1 2 3], 2);"),
            [[1.0, 0, 2, 0, 3, 0]]))
        # phase offset shifts the samples right
        self.assertTrue(np.array_equal(
            val("x = upsample([1 2 3], 2, 1);"),
            [[0.0, 1, 0, 2, 0, 3]]))
        # columns of a matrix, column stays column
        e = env("x = upsample([1 10; 2 20], 2);")
        self.assertTrue(np.array_equal(
            e["x"], [[1.0, 10], [0, 0], [2, 20], [0, 0]]))
        self.assertTrue(np.array_equal(
            val("x = downsample(1:10, 3);"), [[1.0, 4, 7, 10]]))
        self.assertTrue(np.array_equal(
            val("x = downsample(1:10, 3, 1);"), [[2.0, 5, 8]]))
        e = env("x = downsample([1 10; 2 20; 3 30; 4 40], 2);")
        self.assertTrue(np.array_equal(
            e["x"], [[1.0, 10], [3, 30]]))
        with self.assertRaises(EvalError):
            run_source("x = upsample([1 2], 2, 2);")
        with self.assertRaises(EvalError):
            run_source("x = downsample([1 2], 0);")

    def test_resample(self):
        e = env("x = resample(ones(1, 100), 2, 1);")
        self.assertEqual(e["x"].shape, (1, 200))
        # DC passes in the interior
        self.assertTrue(np.allclose(
            e["x"][0, 40:160], 1.0, atol=1e-3))
        # sine at 0.05 cycles/sample downsampled by 2 is the
        # same sine at 0.1 cycles/sample, no phase shift
        e = env("n = 0:199; x = sin(2*pi*0.05*n); "
                "y = resample(x, 1, 2);")
        self.assertEqual(e["y"].shape, (1, 100))
        want = np.sin(2 * math.pi * 0.1 * np.arange(100))
        self.assertLess(
            float(np.max(np.abs(e["y"][0, 20:80]
                                - want[20:80]))), 0.02)
        # length ceil(L*p/q), n and beta accepted, columns
        e = env("y = resample([ones(50,1) 2*ones(50,1)], "
                "3, 2, 10, 5);")
        self.assertEqual(e["y"].shape, (75, 2))
        self.assertTrue(np.allclose(
            e["y"][25:50, 1], 2.0, atol=3e-3))
        with self.assertRaises(EvalError):
            run_source("x = resample([1 2 3], 1.5, 1);")


class TestFiltfiltFilter2(unittest.TestCase):
    def test_filtfilt_dc_and_zero_phase(self):
        self.assertTrue(np.array_equal(
            val("x = filtfilt(1, 1, [1 2 3 4]);"),
            [[1.0, 2, 3, 4]]))
        # unity-DC FIR and IIR both pass a constant exactly
        self.assertTrue(np.allclose(
            val("x = filtfilt([0.25 0.5 0.25], 1, ones(1, 20));"),
            np.ones((1, 20)), atol=1e-12))
        e = env("[b, a] = butter(2, 0.2); "
                "x = filtfilt(b, a, ones(50, 1));")
        self.assertTrue(np.allclose(e["x"], 1.0, atol=1e-9))
        # symmetric pulse stays symmetric, peak stays centred:
        # forward filtering alone would shift it right
        e = env("x = filtfilt([0.25 0.5 0.25], 1, "
                "[0 0 0 1 0 0 0]);")
        self.assertTrue(np.allclose(
            e["x"], e["x"][0, ::-1].reshape(1, -1), atol=1e-14))
        self.assertEqual(int(np.argmax(e["x"])), 3)
        with self.assertRaises(EvalError):
            run_source("x = filtfilt([1 1], [0 1], ones(1, 10));")

    def test_filter2_correlation(self):
        # delta at the centre of 5x5, kernel 1..9: correlation
        # puts the kernel rotated 180 degrees around the delta
        e = env("X = zeros(5); X(3,3) = 1; "
                "x = filter2([1 2 3; 4 5 6; 7 8 9], X);")
        want = np.zeros((5, 5))
        want[1:4, 1:4] = [[9, 8, 7], [6, 5, 4], [3, 2, 1]]
        self.assertTrue(np.allclose(e["x"], want))
        # 'valid': sum h(k,l) X(i+k-1, j+l-1), h = [1 0; 0 -1]
        self.assertTrue(np.allclose(
            val("x = filter2([1 0; 0 -1], [1 2 3; 4 5 6; "
                "7 8 9], 'valid');"),
            [[-4.0, -4], [-4, -4]]))
        # 'full' agrees with conv2(X, rot90(h,2), 'full')
        e = env("h = [1 2; 3 4]; X = [1 2 3; 4 5 6]; "
                "x = filter2(h, X, 'full'); "
                "y = conv2(X, rot90(h, 2), 'full');")
        self.assertTrue(np.allclose(e["x"], e["y"]))
        self.assertEqual(e["x"].shape, (3, 4))
        with self.assertRaises(EvalError):
            run_source("x = filter2([1 1], [1 2], 'bogus');")


if __name__ == "__main__":
    unittest.main()
