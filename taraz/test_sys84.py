#!/usr/bin/env python3
"""Guard for Plan-2 step 84: frequency response, margins,
peak gain, minimal realization and test-signal generation.

freqresp, evalfr, frd, getPeakGain, allmargin, sigma,
minreal and gensig were all undefined, so the documented
Control System Toolbox workflow after step 83 (build and
interconnect a model, then read its frequency response,
margins and peak gain, cancel pole-zero pairs with
minreal, and drive lsim with gensig) died at the first
call although tf, bode, margin and lsim existed.

Witnesses are hand-computed from the documented
definitions.  For G = 1/(s+1): G(j) = (1-j)/2, so
freqresp at w = 1 is 0.5-0.5j and sigma there is
1/sqrt(2); evalfr(G, 1) = 1/2.  The resonant system
1/(s^2+0.2s+1) has zeta = 0.1, peak gain
1/(2*zeta*sqrt(1-zeta^2)) = 5.0252 at
w = sqrt(1-2*zeta^2) = 0.98995.  For 1/(s(s+1)) the gain
crossover solves w^2(w^2+1) = 1, w = 0.78615, phase
-90-atan(w) = -128.17 deg, so the phase margin is
51.83 deg and the delay margin is PM(rad)/w = 1.1507 s;
there is no phase crossover, so the gain margin is Inf.
minreal cancels exact pole-zero pairs:
(s+1)/((s+1)(s+2)) = 1/(s+2) and the step-83
feedback(pid(1,1), tf(1,[1 1])) = (s+1)^2/(s+1)^2
reduces to the constant 1.  gensig('square', 4, 8, 1)
is +1 on [0,2) and [4,6), -1 elsewhere on 0:8;
gensig('sin', 2*pi, ...) sampled at pi/2 steps is
0,1,0,-1,...; gensig('pulse', 4, 8, 1) is 1 at
t = 0,4,8 and 0 elsewhere.  In Taraz an frd model is a
struct with ResponseData and Frequency columns and Ts,
as tf/ss/zpk already are structs.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name])


class TestFreqresp(unittest.TestCase):
    def test_at_w1(self):
        e = env("h = freqresp(tf(1, [1 1]), 1)")
        np.testing.assert_allclose(
            arr(e, "h"), [[0.5 - 0.5j]], atol=1e-12)

    def test_vector_column(self):
        e = env("h = freqresp(tf(1, [1 1]), [0 1])")
        np.testing.assert_allclose(
            arr(e, "h"), [[1], [0.5 - 0.5j]], atol=1e-12)

    def test_default_grid_second_output(self):
        e = env("[h, w] = freqresp(tf(1, [1 1]))")
        self.assertEqual(arr(e, "h").shape,
                         arr(e, "w").shape)
        self.assertGreater(arr(e, "w").size, 10)

    def test_discrete_on_unit_circle(self):
        # H(z) = 1/(z-0.5), Ts = 1, w = pi -> z = -1
        e = env("h = freqresp(tf(1, [1 -0.5], 1), pi)")
        np.testing.assert_allclose(
            arr(e, "h"), [[-2 / 3]], atol=1e-12)

    def test_negative_frequency_rejected(self):
        with self.assertRaises(EvalError):
            env("h = freqresp(tf(1, [1 1]), -1)")


class TestEvalfr(unittest.TestCase):
    def test_real_point(self):
        e = env("y = evalfr(tf(1, [1 1]), 1)")
        np.testing.assert_allclose(
            arr(e, "y").astype(complex), [[0.5]],
            atol=1e-12)

    def test_imaginary_point(self):
        e = env("y = evalfr(tf(1, [1 1]), 1i)")
        np.testing.assert_allclose(
            arr(e, "y"), [[0.5 - 0.5j]], atol=1e-12)

    def test_discrete_point_is_z(self):
        e = env("y = evalfr(tf(1, [1 -0.5], 1), 1)")
        np.testing.assert_allclose(
            arr(e, "y").astype(complex), [[2]],
            atol=1e-12)


class TestFrd(unittest.TestCase):
    def test_from_system(self):
        e = env("F = frd(tf(1, [1 1]), [0 1]);"
                "r = F.ResponseData; f = F.Frequency")
        np.testing.assert_allclose(
            arr(e, "r"), [[1], [0.5 - 0.5j]], atol=1e-12)
        np.testing.assert_allclose(
            arr(e, "f"), [[0], [1]], atol=1e-12)

    def test_from_data_and_freqresp(self):
        e = env("F = frd([1; 0.5-0.5i], [0; 1]);"
                "h = freqresp(F, 1)")
        np.testing.assert_allclose(
            arr(e, "h"), [[0.5 - 0.5j]], atol=1e-12)

    def test_freqresp_off_grid_rejected(self):
        with self.assertRaises(EvalError):
            env("F = frd(tf(1, [1 1]), [0 1]);"
                "h = freqresp(F, 2)")


class TestPeakGainSigma(unittest.TestCase):
    def test_resonant_peak(self):
        e = env("[g, f] = getPeakGain(tf(1, [1 0.2 1]))")
        zeta = 0.1
        np.testing.assert_allclose(
            arr(e, "g"),
            [[1 / (2 * zeta * np.sqrt(1 - zeta ** 2))]],
            rtol=1e-6)
        np.testing.assert_allclose(
            arr(e, "f"), [[np.sqrt(1 - 2 * zeta ** 2)]],
            rtol=1e-6)

    def test_first_order_peak_at_zero(self):
        e = env("[g, f] = getPeakGain(tf(2, [1 1]))")
        np.testing.assert_allclose(arr(e, "g"), [[2]],
                                   rtol=1e-9)
        np.testing.assert_allclose(arr(e, "f"), [[0]],
                                   atol=1e-9)

    def test_sigma_siso_is_magnitude(self):
        e = env("sv = sigma(tf(1, [1 1]), [0 1])")
        np.testing.assert_allclose(
            arr(e, "sv"), [[1], [1 / np.sqrt(2)]],
            atol=1e-12)


class TestAllmargin(unittest.TestCase):
    def test_integrator_plus_lag(self):
        e = env("S = allmargin(tf(1, [1 1 0]));"
                "gm = S.GainMargin; pm = S.PhaseMargin;"
                "wcp = S.PMFrequency; dm = S.DelayMargin;"
                "st = S.Stable")
        self.assertTrue(np.isinf(arr(e, "gm").ravel()[0]))
        w = np.sqrt((np.sqrt(5) - 1) / 2)
        pm = 90 - np.degrees(np.arctan(w))
        np.testing.assert_allclose(arr(e, "wcp"), [[w]],
                                   rtol=1e-6)
        np.testing.assert_allclose(arr(e, "pm"), [[pm]],
                                   rtol=1e-6)
        np.testing.assert_allclose(
            arr(e, "dm"), [[np.radians(pm) / w]],
            rtol=1e-6)
        self.assertTrue(bool(arr(e, "st").ravel()[0]))

    def test_gain_margin_finite(self):
        # 10/(s+1)^3: phase -180 at w = sqrt(3),
        # |G| = 10/8 there, so GM = 0.8 and unstable.
        e = env("S = allmargin(tf(10, [1 3 3 1]));"
                "gm = S.GainMargin; wcg = S.GMFrequency;"
                "st = S.Stable")
        np.testing.assert_allclose(arr(e, "gm"), [[0.8]],
                                   rtol=1e-6)
        np.testing.assert_allclose(
            arr(e, "wcg"), [[np.sqrt(3)]], rtol=1e-6)
        self.assertFalse(bool(arr(e, "st").ravel()[0]))


class TestMinreal(unittest.TestCase):
    def test_cancel_one_pair(self):
        e = env("H = minreal(tf([1 1], [1 3 2]));"
                "num = H.Numerator; den = H.Denominator")
        np.testing.assert_allclose(arr(e, "num"), [[1]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "den"), [[1, 2]],
                                   atol=1e-9)

    def test_cancel_feedback_pid(self):
        e = env("H = minreal(feedback(pid(1, 1),"
                " tf(1, [1 1])));"
                "num = H.Numerator; den = H.Denominator")
        np.testing.assert_allclose(arr(e, "num"), [[1]],
                                   atol=1e-9)
        np.testing.assert_allclose(arr(e, "den"), [[1]],
                                   atol=1e-9)

    def test_no_cancellation_keeps_system(self):
        e = env("H = minreal(tf(1, [1 3 2]));"
                "den = H.Denominator")
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 3, 2]], atol=1e-9)

    def test_tol_cancels_near_pair(self):
        e = env("H = minreal(tf([1 1.001], [1 3 2]),"
                " 0.01); den = H.Denominator")
        self.assertEqual(arr(e, "den").shape, (1, 2))


class TestGensig(unittest.TestCase):
    def test_square(self):
        e = env("[u, t] = gensig('square', 4, 8, 1)")
        np.testing.assert_allclose(
            arr(e, "t"), np.arange(9).reshape(-1, 1))
        np.testing.assert_allclose(
            arr(e, "u"),
            [[1], [1], [-1], [-1], [1], [1], [-1], [-1],
             [1]])

    def test_sin(self):
        e = env("[u, t] = gensig('sin', 2*pi, 2*pi, pi/2)")
        np.testing.assert_allclose(
            arr(e, "u"), [[0], [1], [0], [-1], [0]],
            atol=1e-12)

    def test_pulse(self):
        e = env("[u, t] = gensig('pulse', 4, 8, 1)")
        np.testing.assert_allclose(
            arr(e, "u"),
            [[1], [0], [0], [0], [1], [0], [0], [0], [1]])

    def test_unknown_type_rejected(self):
        with self.assertRaises(EvalError):
            env("[u, t] = gensig('triangle', 4, 8, 1)")

    def test_drives_lsim(self):
        # square wave into 1/(s+1): output stays bounded
        # and ends near the +1 steady state sign.
        e = env("[u, t] = gensig('square', 80, 40, 0.1);"
                "y = lsim(tf(1, [1 1]), u, t);"
                "yend = y(end)")
        self.assertGreater(float(arr(e, "yend").ravel()[0]), 0.9)


if __name__ == "__main__":
    unittest.main()
