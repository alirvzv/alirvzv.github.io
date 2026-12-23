#!/usr/bin/env python3
"""Guard for Plan-2 step 92: digital baseband modulation.

pammod/pamdemod, pskmod/pskdemod, qammod/qamdemod and
bi2de/de2bi were all undefined, so a real MATLAB script
running the documented digital link workflow (bits ->
bi2de -> qammod -> qamdemod -> de2bi, as in the MathWorks
16-QAM example) died at the first call.

Witnesses are hand-computed from the documented
constellations.  PAM levels are 2*m-M+1 (minimum distance
2), so pammod(0:3,4,'bin') = [-3 -1 1 3]; Gray labels the
ascending levels 00,01,11,10, so the Gray sequence for
symbols 0..3 is [-3 -1 3 1].  PSK symbol m sits at angle
phaseoffset + 2*pi*pos/M counter-clockwise, bin label =
pos, Gray label = gray(pos).  Square QAM is two PAM axes
with minimum distance 2: bin order runs down column-wise
from the upper-left point (the documented custom-vector
order), so qammod(0:3,4,'bin') =
[-1+1i -1-1i 1+1i 1-1i] and 16-QAM symbol 0 is -3+3i,
symbol 15 is 3-3i; Gray codes the I index and the
top-down Q index independently, so adjacent points
differ in exactly one bit.  bi2de/de2bi default to
'right-msb' (first column is the lowest digit).
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name])


class TestPam(unittest.TestCase):
    def test_bin_levels(self):
        e = env("y = pammod(0:3, 4, 0, 'bin')")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [-3, -1, 1, 3], atol=1e-14)

    def test_gray_levels_default(self):
        e = env("y = pammod(0:3, 4)")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [-3, -1, 3, 1], atol=1e-14)

    def test_initial_phase_rotates(self):
        e = env("y = pammod(1, 2, pi/2, 'bin')")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [1j], atol=1e-14)

    def test_demod_nearest_and_roundtrip(self):
        e = env("x = [0 5 2 7 7 1]; "
                "z = pamdemod(pammod(x, 8), 8); "
                "w = pamdemod([-2.4 0.4 9], 4, 0, 'bin')")
        np.testing.assert_array_equal(
            arr(e, "z").ravel(), [0, 5, 2, 7, 7, 1])
        # nearest bin levels -3, 1, 3
        np.testing.assert_array_equal(
            arr(e, "w").ravel(), [0, 2, 3])


class TestPsk(unittest.TestCase):
    def test_bin_angles(self):
        e = env("y = pskmod(0:3, 4, 0, 'bin')")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [1, 1j, -1, -1j],
            atol=1e-14)

    def test_gray_angles_default(self):
        # Gray labels CCW: 00, 01, 11, 10 -> symbols
        # 0,1,3,2 at angles 0, pi/2, pi, 3pi/2, so
        # symbol order 0..3 gives 1, 1i, -1i, -1.
        e = env("y = pskmod(0:3, 4)")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [1, 1j, -1j, -1],
            atol=1e-14)

    def test_phase_offset_and_roundtrip(self):
        e = env("y = pskmod(0, 4, pi/4, 'bin'); "
                "x = 0:7; "
                "z = pskdemod(pskmod(x, 8, pi/8), 8, pi/8)")
        np.testing.assert_allclose(
            arr(e, "y").ravel(),
            [complex(math.sqrt(0.5), math.sqrt(0.5))],
            atol=1e-14)
        np.testing.assert_array_equal(
            arr(e, "z").ravel(), list(range(8)))


class TestQam(unittest.TestCase):
    def test_bin_four(self):
        e = env("y = qammod(0:3, 4, 'bin')")
        np.testing.assert_allclose(
            arr(e, "y").ravel(),
            [-1 + 1j, -1 - 1j, 1 + 1j, 1 - 1j],
            atol=1e-14)

    def test_bin_sixteen_corners(self):
        e = env("a = qammod(0, 16, 'bin'); "
                "b = qammod(15, 16, 'bin'); "
                "c = qammod(5, 16, 'bin')")
        np.testing.assert_allclose(
            arr(e, "a").ravel(), [-3 + 3j], atol=1e-14)
        np.testing.assert_allclose(
            arr(e, "b").ravel(), [3 - 3j], atol=1e-14)
        # 5 = col 1 (I=-1), row 1 from top (Q=1)
        np.testing.assert_allclose(
            arr(e, "c").ravel(), [-1 + 1j], atol=1e-14)

    def test_gray_adjacent_one_bit(self):
        e = env("y = qammod(0:15, 16)")
        pts = arr(e, "y").ravel()
        self.assertEqual(len(set(pts.tolist())), 16)
        for s in range(16):
            for t in range(16):
                if abs(pts[s] - pts[t]) == 2:
                    self.assertEqual(
                        bin(s ^ t).count("1"), 1,
                        f"{s} vs {t}")
        # symbol 0 is the upper-left corner in both orders
        np.testing.assert_allclose(
            pts[0], -3 + 3j, atol=1e-14)

    def test_custom_order(self):
        # documented: first element is the upper-left
        # point, then down column-wise
        e = env("y = qammod(0:3, 4, [0 3 1 2])")
        np.testing.assert_allclose(
            arr(e, "y").ravel(),
            [-1 + 1j, 1 + 1j, 1 - 1j, -1 - 1j],
            atol=1e-14)

    def test_unit_average_power(self):
        e = env("y = qammod(0:15, 16, 'bin', "
                "'UnitAveragePower', true); "
                "p = mean(abs(y).^2)")
        # unscaled average power of 16-QAM is 10
        np.testing.assert_allclose(
            arr(e, "p").ravel(), [1], atol=1e-14)
        np.testing.assert_allclose(
            arr(e, "y").ravel()[0],
            (-3 + 3j) / math.sqrt(10), atol=1e-14)

    def test_roundtrip_and_bit_io(self):
        e = env("x = [0 7 15 3 9]; "
                "z = qamdemod(qammod(x, 16), 16); "
                "bits = [0;0;0;1; 1;1;1;1]; "
                "s = qammod(bits, 16, 'InputType', 'bit'); "
                "b = qamdemod(s, 16, 'OutputType', 'bit')")
        np.testing.assert_array_equal(
            arr(e, "z").ravel(), [0, 7, 15, 3, 9])
        np.testing.assert_array_equal(
            arr(e, "b").ravel(),
            [0, 0, 0, 1, 1, 1, 1, 1])


class TestBi2deDe2bi(unittest.TestCase):
    def test_right_msb_default(self):
        e = env("a = bi2de([1 0 1]); "
                "b = bi2de([1 0 1], 'left-msb'); "
                "c = de2bi(5); d = de2bi(5, 4, 'left-msb')")
        np.testing.assert_array_equal(arr(e, "a").ravel(), [5])
        np.testing.assert_array_equal(arr(e, "b").ravel(), [5])
        np.testing.assert_array_equal(
            arr(e, "c").ravel(), [1, 0, 1])
        np.testing.assert_array_equal(
            arr(e, "d").ravel(), [0, 1, 0, 1])

    def test_asymmetric_and_rows(self):
        e = env("a = bi2de([1 1 0]); "
                "b = bi2de([1 1 0], 'left-msb'); "
                "c = de2bi([3; 6], 3); "
                "d = bi2de(c)")
        np.testing.assert_array_equal(arr(e, "a").ravel(), [3])
        np.testing.assert_array_equal(arr(e, "b").ravel(), [6])
        np.testing.assert_array_equal(
            arr(e, "c"), [[1, 1, 0], [0, 1, 1]])
        np.testing.assert_array_equal(
            arr(e, "d").ravel(), [3, 6])

    def test_base_p(self):
        e = env("a = bi2de([2 1], 3); "
                "b = de2bi(5, [], 3); "
                "c = de2bi(5, 3, 3, 'left-msb')")
        np.testing.assert_array_equal(arr(e, "a").ravel(), [5])
        np.testing.assert_array_equal(
            arr(e, "b").ravel(), [2, 1])
        np.testing.assert_array_equal(
            arr(e, "c").ravel(), [0, 1, 2])


class TestDigitalLink(unittest.TestCase):
    def test_documented_link_workflow(self):
        # bits -> bi2de -> qammod -> qamdemod -> de2bi
        e = env("bits = [0 0 0 1; 1 0 1 0; 1 1 1 1]; "
                "sym = bi2de(bits, 'left-msb'); "
                "tx = qammod(sym, 16); "
                "rx = qamdemod(tx, 16); "
                "out = de2bi(rx, 4, 'left-msb')")
        np.testing.assert_array_equal(
            arr(e, "sym").ravel(), [1, 10, 15])
        np.testing.assert_array_equal(
            arr(e, "out"), [[0, 0, 0, 1],
                            [1, 0, 1, 0],
                            [1, 1, 1, 1]])

    def test_bad_inputs_rejected(self):
        for src in ("y = qammod(16, 16)",
                    "y = pskmod(0, 3)",
                    "y = pammod(-1, 4)",
                    "y = qammod(0, 8)",
                    "d = bi2de([0 2])",
                    "b = de2bi(-1)",
                    "b = de2bi(8, 3)"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
