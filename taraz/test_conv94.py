#!/usr/bin/env python3
"""Guard for Plan-2 step 94: convolutional coding.

poly2trellis, istrellis, convenc and vitdec were all
undefined, so the documented MathWorks workflow
(trellis = poly2trellis(7,[171 133]); code = convenc(msg,
trellis); decoded = vitdec(code,trellis,34,'trunc','hard'))
died at poly2trellis.

Witnesses are the documented MathWorks examples and
hand-computed values.  poly2trellis(3,[6 7]) is the
manually specified trellis of the convenc reference page:
nextStates [0 2;0 2;1 3;1 3], outputs [0 3;1 2;3 0;2 1]
(generator 6 = binary 110, 7 = binary 111, leftmost bit
MSB, state = previous two inputs).  The same page encodes
ones(3,1) under poly2trellis(7,[171 133]) to [1 1 0 1 1 0]
and, punctured with [1;1;0], to [1 1 1 1].
poly2trellis([5 4],[23 35 0;0 5 13]) has 4 input symbols,
8 output symbols and 128 states.  The feedback example
poly2trellis(5,[37 33],37) is systematic: the first output
bit of each pair equals the input bit.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestPoly2trellis(unittest.TestCase):
    def test_documented_67_trellis(self):
        e = env("t = poly2trellis(3, [6 7]); "
                "ns = t.nextStates; ou = t.outputs; "
                "a = t.numInputSymbols; "
                "b = t.numOutputSymbols; c = t.numStates")
        np.testing.assert_array_equal(
            arr(e, "ns"), [[0, 2], [0, 2], [1, 3], [1, 3]])
        np.testing.assert_array_equal(
            arr(e, "ou"), [[0, 3], [1, 2], [3, 0], [2, 1]])
        self.assertEqual(arr(e, "a").item(), 2)
        self.assertEqual(arr(e, "b").item(), 4)
        self.assertEqual(arr(e, "c").item(), 4)

    def test_documented_sizes(self):
        e = env("t = poly2trellis(7, [171 133]); "
                "a = t.numStates; "
                "u = poly2trellis([5 4], [23 35 0; 0 5 13]); "
                "b = [u.numInputSymbols u.numOutputSymbols "
                "u.numStates]")
        self.assertEqual(arr(e, "a").item(), 64)
        np.testing.assert_array_equal(arr(e, "b"), [[4, 8, 128]])

    def test_istrellis(self):
        e = env("t = poly2trellis(3, [6 7]); "
                "a = istrellis(t); "
                "bad = struct('numInputSymbols', 3, "
                "'numOutputSymbols', 4, 'numStates', 4, "
                "'nextStates', [0 2;0 2;1 3;1 3], "
                "'outputs', [0 3;1 2;3 0;2 1]); "
                "b = istrellis(bad); c = istrellis(5)")
        self.assertTrue(bool(np.asarray(e["a"]).item()))
        self.assertFalse(bool(np.asarray(e["b"]).item()))
        self.assertFalse(bool(np.asarray(e["c"]).item()))

    def test_bad_octal_rejected(self):
        with self.assertRaises(EvalError):
            env("t = poly2trellis(3, [6 8])")


class TestConvenc(unittest.TestCase):
    def test_documented_ones_and_puncture(self):
        e = env("t = poly2trellis(7, [171 133]); "
                "c = convenc(ones(3,1), t); "
                "p = convenc(ones(3,1), t, [1;1;0])")
        np.testing.assert_array_equal(
            arr(e, "c").ravel(), [1, 1, 0, 1, 1, 0])
        np.testing.assert_array_equal(
            arr(e, "p").ravel(), [1, 1, 1, 1])

    def test_systematic_feedback(self):
        e = env("rng(3); msg = randi([0 1], 40, 1); "
                "t = poly2trellis(5, [37 33], 37); "
                "c = convenc(msg, t); "
                "first = c(1:2:end)")
        np.testing.assert_array_equal(
            arr(e, "first").ravel(), arr(e, "msg").ravel())

    def test_piecewise_state(self):
        e = env("rng(4); msg = randi([0 1], 30, 1); "
                "t = poly2trellis(7, [171 133]); "
                "whole = convenc(msg, t); "
                "[c1, fs] = convenc(msg(1:12), t); "
                "[c2, fs2] = convenc(msg(13:end), t, fs); "
                "joined = [c1; c2]")
        np.testing.assert_array_equal(
            arr(e, "joined"), arr(e, "whole"))

    def test_rate23_length(self):
        e = env("t = poly2trellis([5 4], [23 35 0; 0 5 13]); "
                "c = convenc(ones(10,1), t); n = length(c)")
        self.assertEqual(arr(e, "n").item(), 15)


class TestVitdec(unittest.TestCase):
    def test_trunc_hard_roundtrip_and_one_error(self):
        e = env("rng(5); msg = randi([0 1], 70, 1); "
                "t = poly2trellis(7, [171 133]); "
                "c = convenc(msg, t); "
                "d = vitdec(c, t, 34, 'trunc', 'hard'); "
                "c2 = c; c2(50) = 1 - c2(50); "
                "d2 = vitdec(c2, t, 34, 'trunc', 'hard')")
        np.testing.assert_array_equal(arr(e, "d"), arr(e, "msg"))
        np.testing.assert_array_equal(
            arr(e, "d2"), arr(e, "msg"))

    def test_term_roundtrip(self):
        e = env("rng(6); msg = [randi([0 1], 40, 1); "
                "zeros(6,1)]; "
                "t = poly2trellis(7, [171 133]); "
                "c = convenc(msg, t); "
                "d = vitdec(c, t, 34, 'term', 'hard')")
        np.testing.assert_array_equal(arr(e, "d"), arr(e, "msg"))

    def test_soft_and_unquant(self):
        e = env("rng(7); msg = randi([0 1], 60, 1); "
                "t = poly2trellis(7, [171 133]); "
                "c = convenc(msg, t); "
                "q = c * 7; "
                "d = vitdec(q, t, 34, 'trunc', 'soft', 3); "
                "u = (2*c - 1) * 0.8; "
                "d2 = vitdec(u, t, 34, 'trunc', 'unquant')")
        np.testing.assert_array_equal(arr(e, "d"), arr(e, "msg"))
        np.testing.assert_array_equal(
            arr(e, "d2"), arr(e, "msg"))

    def test_punctured_roundtrip(self):
        e = env("rng(8); msg = randi([0 1], 99, 1); "
                "t = poly2trellis(7, [171 133]); "
                "p = [1;1;1;0;0;1]; "
                "c = convenc(msg, t, p); "
                "d = vitdec(c, t, 34, 'trunc', 'hard', p)")
        np.testing.assert_array_equal(arr(e, "d"), arr(e, "msg"))

    def test_feedback_roundtrip(self):
        e = env("rng(9); msg = randi([0 1], 70, 1); "
                "t = poly2trellis(5, [37 33], 37); "
                "c = convenc(msg, t); "
                "d = vitdec(c, t, 34, 'trunc', 'hard')")
        np.testing.assert_array_equal(arr(e, "d"), arr(e, "msg"))

    def test_bad_mode_rejected(self):
        with self.assertRaises(EvalError):
            env("t = poly2trellis(3, [6 7]); "
                "d = vitdec([0;0], t, 5, 'bogus', 'hard')")


if __name__ == "__main__":
    unittest.main()
