#!/usr/bin/env python3
"""Guard for Plan-2 step 100: FSK and MSK modulation.

fskmod, fskdemod, mskmod and mskdemod were all undefined, so the
documented MathWorks frequency/continuous-phase modulation
workflows died at the first call even though pskmod/qammod/awgn/
biterr (steps 92-93) and berawgn 'fsk'/'msk' (step 99) existed.

Witnesses are hand-known waveform facts, not the implementation:
FSK tones are centred, so M=2, freqsep=2, Fs=8 gives phase steps
of -pi/4 and +pi/4 per sample for symbols 0 and 1 (bin order);
Gray order labels tone positions 0,1,3,2 for M=4, so symbol 2 is
the highest tone and symbol 3 the third; 'discont' restarts each
symbol at phase 0 while 'cont' carries phase across the boundary;
every sample has unit magnitude and demodulation inverts
modulation exactly, also under a constant phase rotation
(noncoherent tone correlation).  MSK advances phase by exactly
+/-pi/2 per bit: nondiff [1 1] from phase 0 ends at pi, [1 0]
ends at 0, initphase pi/2 is honoured and phaseout is one of
0, pi/2, pi, 3*pi/2; demodulation inverts modulation for both
'diff' (default) and 'nondiff', per column for matrix input.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=complex)


def col(e, name):
    return arr(e, name).ravel(order="F")


class TestFsk(unittest.TestCase):
    def test_binary_tones_centred(self):
        e = env("y0 = fskmod(0, 2, 2, 4, 8, 'discont', 'bin');"
                "y1 = fskmod(1, 2, 2, 4, 8, 'discont', 'bin')")
        n = np.arange(4)
        np.testing.assert_allclose(
            col(e, "y0"), np.exp(-1j * np.pi / 4 * n), atol=1e-12)
        np.testing.assert_allclose(
            col(e, "y1"), np.exp(1j * np.pi / 4 * n), atol=1e-12)

    def test_gray_order_highest_tone(self):
        # M=4, freqsep=2, Fs=16: tones at -3,-1,1,3 Hz; Gray
        # labels positions 0,1,3,2 so symbol 2 -> +3 Hz and
        # symbol 3 -> +1 Hz.
        e = env("a = fskmod(2, 4, 2, 4, 16, 'discont');"
                "b = fskmod(3, 4, 2, 4, 16, 'discont')")
        n = np.arange(4)
        np.testing.assert_allclose(
            col(e, "a"), np.exp(2j * np.pi * 3 * n / 16),
            atol=1e-12)
        np.testing.assert_allclose(
            col(e, "b"), np.exp(2j * np.pi * 1 * n / 16),
            atol=1e-12)

    def test_cont_vs_discont(self):
        e = env("c = fskmod([1;1], 2, 2, 4, 8, 'cont', 'bin');"
                "d = fskmod([1;1], 2, 2, 4, 8, 'discont', 'bin')")
        c, d = col(e, "c"), col(e, "d")
        # cont: one unbroken +pi/4-per-sample ramp of 8 samples.
        np.testing.assert_allclose(
            c, np.exp(1j * np.pi / 4 * np.arange(8)), atol=1e-12)
        # discont: second symbol restarts at phase 0.
        np.testing.assert_allclose(d[4:], d[:4], atol=1e-12)
        self.assertAlmostEqual(abs(d[4] - 1), 0, places=12)

    def test_roundtrip_and_defaults(self):
        e = env("x = [0;3;1;2;2;0];"
                "y = fskmod(x, 4, 8, 8, 32);"
                "z = fskdemod(y, 4, 8, 8, 32);"
                "w = fskdemod(y*exp(1i*0.7), 4, 8, 8, 32);"
                "u = fskmod([0 1; 1 0], 2, 2, 4, 8);"
                "v = fskdemod(u, 2, 2, 4, 8)")
        np.testing.assert_array_equal(
            np.real(arr(e, "z")), [[0], [3], [1], [2], [2], [0]])
        np.testing.assert_array_equal(
            np.real(arr(e, "w")), np.real(arr(e, "z")))
        self.assertEqual(arr(e, "u").shape, (8, 2))
        np.testing.assert_array_equal(
            np.real(arr(e, "v")), [[0, 1], [1, 0]])
        np.testing.assert_allclose(
            np.abs(arr(e, "y")), 1, atol=1e-12)

    def test_errors(self):
        for src in ("y = fskmod(4, 4, 8, 8, 32)",
                    "y = fskmod(0, 3, 8, 8, 32)",
                    "y = fskmod(0, 4, 8, 1, 32)",
                    "y = fskmod(0, 4, 20, 8, 32)",
                    "y = fskmod(0, 4, 8, 8, 32, 'sideways')",
                    "z = fskdemod(ones(7,1), 4, 8, 8, 32)"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


class TestMsk(unittest.TestCase):
    def test_phaseout_hand_known(self):
        e = env("[y1, p1] = mskmod([1;1], 4, 'nondiff');"
                "[y2, p2] = mskmod([1;0], 4, 'nondiff');"
                "[y3, p3] = mskmod([0], 4, 'nondiff', pi/2);"
                "[y4, p4] = mskmod([1;1;1;1], 4, 'nondiff')")
        self.assertAlmostEqual(
            float(np.real(col(e, "p1"))[0]), math.pi, places=12)
        self.assertAlmostEqual(
            float(np.real(col(e, "p2"))[0]), 0.0, places=12)
        self.assertAlmostEqual(
            float(np.real(col(e, "p3"))[0]), 0.0, places=12)
        self.assertAlmostEqual(
            float(np.real(col(e, "p4"))[0]), 0.0, places=12)
        np.testing.assert_allclose(
            np.abs(arr(e, "y1")), 1, atol=1e-12)
        self.assertEqual(arr(e, "y1").shape, (8, 1))

    def test_roundtrip_diff_and_nondiff(self):
        e = env("x = [1;0;1;1;0;0;1;0];"
                "yd = mskmod(x, 8);"
                "zd = mskdemod(yd, 8);"
                "yn = mskmod(x, 8, 'nondiff');"
                "zn = mskdemod(yn, 8, 'nondiff');"
                "yp = mskmod(x, 8, [], pi/2);"
                "zp = mskdemod(yp, 8, [], pi/2)")
        for name in ("zd", "zn", "zp"):
            np.testing.assert_array_equal(
                np.real(arr(e, name)),
                [[1], [0], [1], [1], [0], [0], [1], [0]])

    def test_matrix_columns(self):
        e = env("x = [1 0; 0 1; 1 1];"
                "[y, p] = mskmod(x, 4, 'nondiff', [0 pi/2]);"
                "z = mskdemod(y, 4, 'nondiff', [0 pi/2])")
        self.assertEqual(arr(e, "y").shape, (12, 2))
        np.testing.assert_array_equal(
            np.real(arr(e, "z")), [[1, 0], [0, 1], [1, 1]])
        # col1: +pi/2 -pi/2 +pi/2 = pi/2; col2: pi/2 -pi/2
        # +pi/2 +pi/2 = pi.
        np.testing.assert_allclose(
            np.real(arr(e, "p")), [[math.pi / 2, math.pi]],
            atol=1e-12)

    def test_errors(self):
        for src in ("y = mskmod([0;2], 4)",
                    "y = mskmod([0;1], 0)",
                    "y = mskmod([0;1], 4, 'sideways')",
                    "y = mskmod([0;1], 4, 'diff', pi/3)",
                    "z = mskdemod(ones(7,1), 4)"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
