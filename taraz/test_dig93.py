#!/usr/bin/env python3
"""Guard for Plan-2 step 93: general QAM, DPSK, AWGN channel
and error counting.

genqammod/genqamdemod, dpskmod/dpskdemod, awgn, biterr,
symerr and convertSNR were all undefined, so the documented
MathWorks link workflow (qammod -> awgn(x,snr,'measured') ->
qamdemod -> biterr, and convertSNR for Eb/No) died at awgn.

Witnesses are hand-computed from the documented definitions.
genqammod maps symbol labels onto the given constellation
vector positions ('bin' sequential, 'gray' default labels
position p by gray(p)).  dpskmod adds phaserot + 2*pi*pos/M
to the previous phase, initial phase 0, so dpskmod([0 1 1 0],
4, 0, 'bin') has phases 0, pi/2, pi, pi.  awgn assumes 0 dBW
signal power unless 'measured' or a dBW value is given, so
noise variance is 10^(-snr/10) times signal power; it draws
from the rng stream.  biterr([0 1 1 0],[0 0 1 1]) = 2 errors,
rate 0.5; with k=2, symbols 0 vs 3 differ in 2 bits.
convertSNR: SNR = EbNo + 10*log10(k) - 10*log10(sps).
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name])


class TestGenqam(unittest.TestCase):
    def test_bin_constellation(self):
        e = env("c = [1+1i -1+1i -1-1i 1-1i]; "
                "y = genqammod(0:3, c, 'bin')")
        np.testing.assert_allclose(
            arr(e, "y").ravel(),
            [1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], atol=1e-14)

    def test_gray_default_and_roundtrip(self):
        # gray labels positions 0,1,3,2
        e = env("c = [0 1 2 3]; y = genqammod(0:3, c); "
                "z = genqamdemod(y, c)")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [0, 1, 3, 2], atol=1e-14)
        np.testing.assert_array_equal(
            arr(e, "z").ravel(), [0, 1, 2, 3])

    def test_custom_and_bit_io(self):
        e = env("c = [10 20 30 40]; "
                "y = genqammod(0:3, c, [3 2 1 0]); "
                "bits = [0;1;1;0]; "
                "s = genqammod(bits, c, 'bin', "
                "'InputType', 'bit'); "
                "b = genqamdemod(s, c, 'bin', "
                "'OutputType', 'bit')")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [40, 30, 20, 10], atol=1e-14)
        np.testing.assert_allclose(
            arr(e, "s").ravel(), [20, 30], atol=1e-14)
        np.testing.assert_array_equal(
            arr(e, "b").ravel(), [0, 1, 1, 0])


class TestDpsk(unittest.TestCase):
    def test_bin_phases(self):
        e = env("y = dpskmod([0 1 1 0], 4, 0, 'bin')")
        np.testing.assert_allclose(
            arr(e, "y").ravel(), [1, 1j, -1, -1], atol=1e-14)

    def test_phaserot_and_roundtrip(self):
        e = env("x = [0 3 1 2 2 0 1]; "
                "z = dpskdemod(dpskmod(x, 4, pi/4), 4, pi/4); "
                "w = dpskmod(0, 2, pi/2, 'bin')")
        np.testing.assert_array_equal(
            arr(e, "z").ravel(), [0, 3, 1, 2, 2, 0, 1])
        np.testing.assert_allclose(
            arr(e, "w").ravel(), [1j], atol=1e-14)

    def test_constant_phase_shift_immunity(self):
        # documented: only first symbol suffers a channel
        # phase shift; the rest demodulate exactly
        e = env("x = [1 2 0 3 1]; "
                "rx = dpskmod(x, 4) * exp(1i*0.7); "
                "z = dpskdemod(rx, 4)")
        np.testing.assert_array_equal(
            arr(e, "z").ravel()[1:], [2, 0, 3, 1])


class TestAwgn(unittest.TestCase):
    def test_measured_variance_and_rng(self):
        e = env("rng(7); x = ones(20000,1); "
                "y = awgn(x, 10, 'measured'); "
                "v = var(y); m = mean(y); "
                "rng(7); y2 = awgn(x, 10, 'measured'); "
                "d = max(abs(y - y2))")
        # noise variance 0.1 around mean 1
        self.assertAlmostEqual(float(arr(e, "v")), 0.1,
                               delta=0.01)
        self.assertAlmostEqual(float(arr(e, "m")), 1.0,
                               delta=0.02)
        self.assertEqual(float(arr(e, "d")), 0.0)

    def test_default_zero_dbw_and_complex(self):
        e = env("rng(3); x = 100*ones(20000,1); "
                "y = awgn(x, 10); v = var(y); "
                "rng(3); z = awgn((1+1i)*ones(20000,1), 0, "
                "'measured'); vz = var(z)")
        # default: signal power assumed 1 W, noise var 0.1
        # even though x is huge
        self.assertAlmostEqual(float(arr(e, "v")), 0.1,
                               delta=0.01)
        # complex measured: |x|^2=2, snr 0 -> total noise 2
        self.assertAlmostEqual(float(arr(e, "vz")), 2.0,
                               delta=0.1)

    def test_sigpower_dbw(self):
        e = env("rng(5); y = awgn(zeros(20000,1), 10, 10); "
                "v = var(y)")
        # sigpower 10 dBW, snr 10 -> noise power 1
        self.assertAlmostEqual(float(arr(e, "v")), 1.0,
                               delta=0.05)


class TestErrors(unittest.TestCase):
    def test_biterr_bits(self):
        e = env("[n, r] = biterr([0 1 1 0], [0 0 1 1])")
        self.assertEqual(float(arr(e, "n")), 2.0)
        self.assertEqual(float(arr(e, "r")), 0.5)

    def test_biterr_symbols_k(self):
        e = env("[n, r] = biterr([0 1 2], [3 1 0], 2)")
        # 0^3 = 2 bits, 1^1 = 0, 2^0 = 1 bit
        self.assertEqual(float(arr(e, "n")), 3.0)
        self.assertEqual(float(arr(e, "r")), 0.5)

    def test_symerr_and_rowwise(self):
        e = env("[n, r] = symerr([1 2 3 4], [1 9 3 9]); "
                "[nr, rr] = biterr([0 1; 1 1], [0 0; 1 0], "
                "1, 'row-wise')")
        self.assertEqual(float(arr(e, "n")), 2.0)
        self.assertEqual(float(arr(e, "r")), 0.5)
        np.testing.assert_array_equal(
            arr(e, "nr").ravel(), [1, 1])
        np.testing.assert_allclose(
            arr(e, "rr").ravel(), [0.5, 0.5])


class TestConvertSnr(unittest.TestCase):
    def test_ebno_to_snr(self):
        e = env("s = convertSNR(10, 'ebno', "
                "'samplespersymbol', 4, 'bitspersymbol', 2)")
        self.assertAlmostEqual(
            float(arr(e, "s")),
            10 + 10 * math.log10(2) - 10 * math.log10(4),
            places=12)

    def test_snr_to_ebno_and_esno(self):
        e = env("a = convertSNR(10, 'snr', "
                "'samplespersymbol', 1, 'bitspersymbol', 4); "
                "b = convertSNR(10, 'esno', "
                "'samplespersymbol', 2)")
        self.assertAlmostEqual(
            float(arr(e, "a")), 10 - 10 * math.log10(4),
            places=12)
        self.assertAlmostEqual(
            float(arr(e, "b")), 10 - 10 * math.log10(2),
            places=12)


class TestLink(unittest.TestCase):
    def test_documented_awgn_link(self):
        e = env("rng(11); bits = randi([0 1], 4000, 1); "
                "tx = qammod(bits, 16, 'InputType', 'bit', "
                "'UnitAveragePower', true); "
                "snr = convertSNR(12, 'ebno', "
                "'samplespersymbol', 1, 'bitspersymbol', 4); "
                "rx = awgn(tx, snr, 'measured'); "
                "out = qamdemod(rx, 16, 'OutputType', 'bit', "
                "'UnitAveragePower', true); "
                "[n, ber] = biterr(bits, out)")
        self.assertLess(float(arr(e, "ber")), 0.01)

    def test_bad_inputs_rejected(self):
        for src in ("y = genqammod(4, [1 2 3 4])",
                    "y = dpskmod(0, 3)",
                    "y = awgn([1 2], [1 2])",
                    "[n,r] = biterr([0 1], [0])",
                    "s = convertSNR(10, 'bogus')"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
