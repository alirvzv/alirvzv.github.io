#!/usr/bin/env python3
"""Guard for Plan-2 step 83: dynamic-system model forms and
interconnection.

ss, zpk, pid, feedback, series, parallel, pole and zero
were all undefined, so the documented Control System
Toolbox workflow (build a model with tf/ss/zpk/pid, close
the loop with feedback, interconnect with series/parallel,
read pole/zero) died at the first call although tf, step,
bode and dcgain existed.

Witnesses are hand-computed from the documented
definitions.  feedback(1/(s+1), 1) = 1/(s+2) with pole
-2; positive feedback gives 1/s.  series(1/(s+1),
1/(s+2)) = 1/(s^2+3s+2) and parallel of the same pair is
(2s+3)/(s^2+3s+2).  ss with A=[0 1;-2 -3], B=[0;1],
C=[1 0], D=0 is 1/(s^2+3s+2) with poles -2 and -1.
zpk(-3, [-1 -2], 2) = (2s+6)/(s^2+3s+2).  pid(1,1,1,0.1)
= 1 + 1/s + s/(0.1s+1) = (1.1s^2+1.1s+1)/(0.1s^2+s).
In Taraz a system is a struct: ss carries A/B/C/D/Ts,
zpk carries Z/P/K/Ts and pid carries Kp/Ki/Kd/Tf/Ts, and
each SISO form also carries Numerator/Denominator so the
existing tf consumers (step, bode, dcgain, ...) accept
it.  Interconnection is exact polynomial algebra with no
pole-zero cancellation.  pole/zero return columns sorted
by real then imaginary part; a constant numerator has
the empty 0-by-1 zero set.  Discrete pid (Ts > 0) and
non-conjugate complex zpk roots are rejected by name.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestFeedback(unittest.TestCase):
    def test_unity_feedback(self):
        e = env("G = tf(1, [1 1]); H = feedback(G, 1);"
                "num = H.Numerator; den = H.Denominator;"
                "p = pole(H)")
        np.testing.assert_allclose(arr(e, "num"), [[1]])
        np.testing.assert_allclose(arr(e, "den"), [[1, 2]])
        np.testing.assert_allclose(arr(e, "p"), [[-2]])

    def test_positive_feedback(self):
        e = env("H = feedback(tf(1, [1 1]), 1, +1);"
                "den = H.Denominator; p = pole(H)")
        np.testing.assert_allclose(arr(e, "den"), [[1, 0]])
        np.testing.assert_allclose(arr(e, "p"), [[0]])

    def test_feedback_dynamic_sensor(self):
        # G=1/(s+1), H=1/(s+2): closed = (s+2)/(s^2+3s+3)
        e = env("H = feedback(tf(1, [1 1]), tf(1, [1 2]));"
                "num = H.Numerator; den = H.Denominator")
        np.testing.assert_allclose(arr(e, "num"), [[1, 2]])
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 3, 3]])

    def test_feedback_pid_controller(self):
        # C=(s+1)/s, G=1/(s+1): algebra gives (s+1)^2/(s+1)^2
        # with no pole-zero cancellation.
        e = env("H = feedback(pid(1, 1), tf(1, [1 1]));"
                "num = H.Numerator; den = H.Denominator")
        np.testing.assert_allclose(arr(e, "num"),
                                   [[1, 2, 1]])
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 2, 1]])

    def test_feedback_ts_mismatch(self):
        with self.assertRaises(EvalError):
            env("H = feedback(tf(1, [1 1], 0.1),"
                " tf(1, [1 1], 0.2))")


class TestSeriesParallel(unittest.TestCase):
    def test_series(self):
        e = env("H = series(tf(1, [1 1]), tf(1, [1 2]));"
                "num = H.Numerator; den = H.Denominator;"
                "p = pole(H)")
        np.testing.assert_allclose(arr(e, "num"), [[1]])
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 3, 2]])
        np.testing.assert_allclose(arr(e, "p"), [[-2], [-1]])

    def test_series_scalar_gain(self):
        e = env("H = series(tf(1, [1 1]), 2);"
                "num = H.Numerator; den = H.Denominator")
        np.testing.assert_allclose(arr(e, "num"), [[2]])
        np.testing.assert_allclose(arr(e, "den"), [[1, 1]])

    def test_parallel(self):
        e = env("H = parallel(tf(1, [1 1]), tf(1, [1 2]));"
                "num = H.Numerator; den = H.Denominator;"
                "z = zero(H)")
        np.testing.assert_allclose(arr(e, "num"), [[2, 3]])
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 3, 2]])
        np.testing.assert_allclose(arr(e, "z"), [[-1.5]])


class TestSs(unittest.TestCase):
    def test_ss_first_order(self):
        e = env("sys = ss(-1, 1, 1, 0); A = sys.A;"
                "num = sys.Numerator; den = sys.Denominator;"
                "p = pole(sys); z = zero(sys); nz = numel(z)")
        np.testing.assert_allclose(arr(e, "A"), [[-1]])
        np.testing.assert_allclose(arr(e, "num"), [[1]])
        np.testing.assert_allclose(arr(e, "den"), [[1, 1]])
        np.testing.assert_allclose(arr(e, "p"), [[-1]])
        self.assertEqual(float(arr(e, "nz")[0, 0]), 0)

    def test_ss_second_order(self):
        e = env("sys = ss([0 1; -2 -3], [0; 1], [1 0], 0);"
                "num = sys.Numerator; den = sys.Denominator;"
                "p = pole(sys)")
        np.testing.assert_allclose(arr(e, "num"), [[1]],
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 3, 2]], atol=1e-12)
        np.testing.assert_allclose(arr(e, "p"), [[-2], [-1]],
                                   atol=1e-12)

    def test_ss_step_consumer(self):
        e = env("[y, t] = step(ss(-1, 1, 1, 0));"
                "yend = y(end)")
        self.assertGreater(float(arr(e, "yend")[0, 0]), 0.999)

    def test_ss_from_tf(self):
        e = env("sys = ss(tf(1, [1 3 2]));"
                "num = sys.Numerator; den = sys.Denominator;"
                "sz = size(sys.A); p = pole(sys)")
        np.testing.assert_allclose(arr(e, "num"), [[1]])
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 3, 2]])
        np.testing.assert_allclose(arr(e, "sz"), [[2, 2]])
        np.testing.assert_allclose(arr(e, "p"), [[-2], [-1]],
                                   atol=1e-12)

    def test_ss_mimo_pole(self):
        e = env("sys = ss(diag([-1 -2]), eye(2), eye(2),"
                " zeros(2)); p = pole(sys); A = sys.A")
        np.testing.assert_allclose(arr(e, "p"), [[-2], [-1]])
        np.testing.assert_allclose(arr(e, "A"),
                                   [[-1, 0], [0, -2]])

    def test_ss_dimension_mismatch(self):
        with self.assertRaises(EvalError):
            env("sys = ss([0 1; -2 -3], [1; 1; 1], [1 0], 0)")


class TestZpk(unittest.TestCase):
    def test_zpk_no_zero(self):
        e = env("sys = zpk([], [-1 -2], 1);"
                "num = sys.Numerator; den = sys.Denominator;"
                "nz = numel(sys.Z); P = sys.P; p = pole(sys)")
        np.testing.assert_allclose(arr(e, "num"), [[1]])
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 3, 2]])
        self.assertEqual(float(arr(e, "nz")[0, 0]), 0)
        np.testing.assert_allclose(arr(e, "P"), [[-1], [-2]])
        np.testing.assert_allclose(arr(e, "p"), [[-2], [-1]])

    def test_zpk_with_zero_and_gain(self):
        e = env("sys = zpk(-3, [-1 -2], 2);"
                "num = sys.Numerator; den = sys.Denominator;"
                "z = zero(sys); K = sys.K")
        np.testing.assert_allclose(arr(e, "num"), [[2, 6]])
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 3, 2]])
        np.testing.assert_allclose(arr(e, "z"), [[-3]])
        np.testing.assert_allclose(arr(e, "K"), [[2]])

    def test_zpk_from_tf(self):
        e = env("sys = zpk(tf([2 6], [1 3 2]));"
                "Z = sys.Z; P = sort(real(sys.P)); K = sys.K")
        np.testing.assert_allclose(arr(e, "Z"), [[-3]],
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "P"), [[-2], [-1]],
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "K"), [[2]])

    def test_zpk_complex_conjugate_pair(self):
        # poles -1+-i: den = s^2+2s+2
        e = env("sys = zpk([], [-1+1i -1-1i], 1);"
                "den = sys.Denominator")
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 2, 2]], atol=1e-12)

    def test_zpk_nonconjugate_rejected(self):
        with self.assertRaises(EvalError):
            env("sys = zpk([], -1+1i, 1)")


class TestPid(unittest.TestCase):
    def test_pid_proportional_only(self):
        e = env("C = pid(2); num = C.Numerator;"
                "den = C.Denominator; Kp = C.Kp; Ki = C.Ki")
        np.testing.assert_allclose(arr(e, "num"), [[2]])
        np.testing.assert_allclose(arr(e, "den"), [[1]])
        np.testing.assert_allclose(arr(e, "Kp"), [[2]])
        np.testing.assert_allclose(arr(e, "Ki"), [[0]])

    def test_pid_integrator(self):
        e = env("C = pid(0, 1); num = C.Numerator;"
                "den = C.Denominator; p = pole(C)")
        np.testing.assert_allclose(arr(e, "num"), [[1]])
        np.testing.assert_allclose(arr(e, "den"), [[1, 0]])
        np.testing.assert_allclose(arr(e, "p"), [[0]])

    def test_pid_unfiltered_derivative(self):
        # 1 + 2/s + 3s = (3s^2+s+2)/s
        e = env("C = pid(1, 2, 3); num = C.Numerator;"
                "den = C.Denominator; Tf = C.Tf")
        np.testing.assert_allclose(arr(e, "num"),
                                   [[3, 1, 2]])
        np.testing.assert_allclose(arr(e, "den"), [[1, 0]])
        np.testing.assert_allclose(arr(e, "Tf"), [[0]])

    def test_pid_filtered_derivative(self):
        e = env("C = pid(1, 1, 1, 0.1); num = C.Numerator;"
                "den = C.Denominator")
        np.testing.assert_allclose(arr(e, "num"),
                                   [[1.1, 1.1, 1]])
        np.testing.assert_allclose(arr(e, "den"),
                                   [[0.1, 1, 0]])

    def test_pid_discrete_rejected(self):
        with self.assertRaises(EvalError):
            env("C = pid(1, 1, 0, 0, 0.1)")


class TestConversions(unittest.TestCase):
    def test_tf_of_ss_and_zpk(self):
        e = env("H1 = tf(ss(-1, 1, 1, 0));"
                "H2 = tf(zpk(-3, [-1 -2], 2));"
                "n1 = H1.Numerator; d1 = H1.Denominator;"
                "n2 = H2.Numerator; d2 = H2.Denominator")
        np.testing.assert_allclose(arr(e, "n1"), [[1]])
        np.testing.assert_allclose(arr(e, "d1"), [[1, 1]])
        np.testing.assert_allclose(arr(e, "n2"), [[2, 6]])
        np.testing.assert_allclose(arr(e, "d2"),
                                   [[1, 3, 2]])


if __name__ == "__main__":
    unittest.main()
