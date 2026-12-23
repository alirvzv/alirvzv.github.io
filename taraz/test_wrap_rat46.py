#!/usr/bin/env python3
"""Guard for Plan-2 step 46: angle wrapping, rational
approximation and frequency/DFT spacing.

Differential probing against MathWorks' documented lists found
wrapToPi, wrapTo2Pi, wrapTo180, wrapTo360, rat, rats, freqspace
and dftmtx all undefined, so a real MATLAB script wrapping a
phase, printing a rational approximation, building a desired
frequency response or forming a DFT matrix died at the first
call.  Witnesses are MathWorks' own documented examples:
wrapTo2Pi([-2*pi -pi-0.1 -pi -2.8 3.1 pi pi+1 2*pi]) gives
[0 3.0416 3.1416 3.4832 3.1 3.1416 4.1416 6.2832] (0 maps to 0
and 2*pi maps to 2*pi), wrapTo180(-220) = 140, rat(pi) is
'3 + 1/(7 + 1/(16))' = 355/113 and rat(pi, 1e-7) adds the
-294 term giving 104348/33215, rats(pi) is 355/113, freqspace
whole is 0:2/N:2*(N-1)/N with the documented odd/even 2-D
vectors, and dftmtx(n)*x' equals fft(x').
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def val(src, name="x"):
    return run_source(src).env[name]


def env(src):
    return run_source(src).env


class TestWrap(unittest.TestCase):
    def test_wrap_to_2pi_documented(self):
        x = val("x = wrapTo2Pi([-2*pi -pi-0.1 -pi -2.8 3.1 pi "
                "pi+1 2*pi]);")
        want = [0, math.pi - 0.1, math.pi, 2 * math.pi - 2.8,
                3.1, math.pi, math.pi + 1, 2 * math.pi]
        self.assertTrue(np.allclose(x, [want], rtol=0, atol=1e-12))

    def test_wrap_to_pi_closed_both_ends(self):
        x = val("x = wrapToPi([-3*pi -pi -pi-1 0 pi-1 pi pi+1 "
                "3*pi]);")
        want = [-math.pi, -math.pi, math.pi - 1, 0, math.pi - 1,
                math.pi, 1 - math.pi, math.pi]
        self.assertTrue(np.allclose(x, [want], rtol=0, atol=1e-12))

    def test_wrap_degrees_documented(self):
        self.assertEqual(val("x = wrapTo180(-220);")[0, 0], 140.0)
        x = val("x = wrapTo180([-540 -180 180 540 270]);")
        self.assertTrue(np.array_equal(
            x, [[-180, -180, 180, 180, -90]]))
        x = val("x = wrapTo360([-720 -360 0 360 720 -90]);")
        self.assertTrue(np.array_equal(
            x, [[0, 0, 0, 360, 360, 270]]))

    def test_wrap_shape_and_nan(self):
        e = env("x = wrapToPi([0 4*pi; NaN Inf]);")
        self.assertEqual(e["x"].shape, (2, 2))
        self.assertTrue(math.isnan(e["x"][1, 0]))
        self.assertTrue(math.isnan(e["x"][1, 1]))


class TestRat(unittest.TestCase):
    def test_rat_pi_documented(self):
        self.assertEqual(val("x = rat(pi);"),
                         "3 + 1/(7 + 1/(16))")
        e = env("[n, d] = rat(pi);")
        self.assertEqual((e["n"][0, 0], e["d"][0, 0]),
                         (355.0, 113.0))

    def test_rat_pi_tolerance_documented(self):
        self.assertEqual(val("x = rat(pi, 1e-7);"),
                         "3 + 1/(7 + 1/(16 + 1/(-294)))")
        e = env("[n, d] = rat(pi, 1e-7);")
        self.assertEqual((e["n"][0, 0], e["d"][0, 0]),
                         (104348.0, 33215.0))
        self.assertLessEqual(abs(e["n"][0, 0] / e["d"][0, 0]
                                 - math.pi), 1e-7)

    def test_rat_series_and_matrix(self):
        # documented: 1 - 1/2 + ... - 1/6 + 1/7 = 319/420
        e = env("s = 1 - 1/2 + 1/3 - 1/4 + 1/5 - 1/6 + 1/7;"
                "[n, d] = rat(s); r = rats(s);")
        self.assertEqual((e["n"][0, 0], e["d"][0, 0]),
                         (319.0, 420.0))
        self.assertEqual(e["r"].strip(), "319/420")
        e = env("[n, d] = rat([0.5 0.25; -1.5 2]);")
        self.assertTrue(np.array_equal(e["n"], [[1, 1], [-3, 2]]))
        self.assertTrue(np.array_equal(e["d"], [[2, 4], [2, 1]]))

    def test_rats_pi_and_format_rat(self):
        x = val("x = rats(pi);")
        self.assertEqual(x.strip(), "355/113")
        self.assertEqual(len(x), 13)
        self.assertEqual(
            run_source("format rat; disp(pi); format short;")
            .output, ["355/113"])

    def test_rat_errors(self):
        with self.assertRaises(EvalError):
            run_source("x = rat(pi, -1);")
        with self.assertRaises(EvalError):
            run_source("x = rats(pi, 0);")


class TestFreqspaceDftmtx(unittest.TestCase):
    def test_freqspace_1d_and_whole(self):
        x = val("x = freqspace(4);")
        self.assertTrue(np.array_equal(x, [[0, 0.5, 1]]))
        x = val("x = freqspace(5);")
        self.assertTrue(np.allclose(x, [[0, 0.4, 0.8]]))
        x = val("x = freqspace(4, 'whole');")
        self.assertTrue(np.array_equal(x, [[0, 0.5, 1, 1.5]]))

    def test_freqspace_2d_odd_even_meshgrid(self):
        e = env("[f1, f2] = freqspace(5);")
        self.assertTrue(np.allclose(
            e["f1"], [[-0.8, -0.4, 0, 0.4, 0.8]]))
        self.assertTrue(np.array_equal(e["f1"], e["f2"]))
        e = env("[f1, f2] = freqspace([4 6]);")
        self.assertTrue(np.allclose(
            e["f1"], [[-1, -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3]]))
        self.assertTrue(np.allclose(
            e["f2"], [[-1, -0.5, 0, 0.5]]))
        e = env("[x, y] = freqspace([4 6], 'meshgrid');")
        self.assertEqual(e["x"].shape, (4, 6))
        self.assertEqual(e["y"].shape, (4, 6))
        self.assertTrue(np.allclose(e["x"][0],
                                    [-1, -2 / 3, -1 / 3, 0,
                                     1 / 3, 2 / 3]))
        self.assertTrue(np.allclose(e["y"][:, 0],
                                    [-1, -0.5, 0, 0.5]))

    def test_dftmtx_matches_fft(self):
        e = env("x = [1 2 0 -1 3]; A = dftmtx(5);"
                "y = A * x'; z = fft(x'); w = x * A;")
        self.assertTrue(np.allclose(e["y"], e["z"], atol=1e-12))
        self.assertTrue(np.allclose(e["w"], e["z"].T, atol=1e-12))
        e = env("A = dftmtx(4); x = conj(A) / 4 * A;")
        self.assertTrue(np.allclose(e["x"], np.eye(4),
                                    atol=1e-12))
        self.assertEqual(val("x = size(dftmtx(0));").tolist(),
                         [[0, 0]])

    def test_freq_errors(self):
        with self.assertRaises(EvalError):
            run_source("x = freqspace(0);")
        with self.assertRaises(EvalError):
            run_source("x = freqspace(4, 'bogus');")
        with self.assertRaises(EvalError):
            run_source("x = dftmtx(-2);")


if __name__ == "__main__":
    unittest.main()
