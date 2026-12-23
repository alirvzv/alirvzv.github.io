#!/usr/bin/env python3
"""Guard for Plan-2 step 101: OFDM modulation/demodulation.

ofdmmod and ofdmdemod were both undefined, so the documented
MathWorks OFDM workflows died at the first call even though
qammod/pskmod/awgn and the FSK/MSK pair (step 100) existed.

Witnesses are hand-known or documented facts, not the
implementation: subcarrier indices use centred ordering
(index 1 is the most negative frequency, index nfft/2+1 is DC
for even nfft), the IFFT is normalised by 1/nfft, and the
cyclic prefix copies the last cplen samples.  So with nfft=8 a
DC-only grid of height 8 modulates to all ones, a height-8
entry on subcarrier 1 (frequency -4) to alternating +1/-1, and
subcarrier 8 (frequency +3) to exp(2*pi*i*3*n/8).  The
documented 64-FFT packing (nulls [1:6 33 60:64], pilots
[12 26 40 54], 48 data carriers) and the documented varying
cplen=[16 32] demodulation example must round-trip exactly,
as must oversampling (OversamplingFactor pair; the name=value
spelling is not parsed by Taraz) and per-antenna 3-D input.
A symbol offset one sample before the symbol start rotates a
frequency-k subcarrier by exp(-2*pi*i*k/nfft).
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def col(e, name):
    return np.asarray(e[name], dtype=complex).ravel(order="F")


class TestOfdmMod(unittest.TestCase):
    def test_dc_only_all_ones(self):
        e = env("x = zeros(8,1); x(5) = 8; y = ofdmmod(x, 8, 2)")
        np.testing.assert_allclose(col(e, "y"), np.ones(10),
                                   atol=1e-12)

    def test_most_negative_subcarrier_alternates(self):
        e = env("x = zeros(8,1); x(1) = 8; y = ofdmmod(x, 8, 2)")
        want = np.array([1, -1] * 5, dtype=complex)
        np.testing.assert_allclose(col(e, "y"), want, atol=1e-12)

    def test_highest_subcarrier_tone_and_cp(self):
        e = env("x = zeros(8,1); x(8) = 8; y = ofdmmod(x, 8, 2)")
        n = np.arange(8)
        sym = np.exp(2j * np.pi * 3 * n / 8)
        want = np.concatenate([sym[-2:], sym])
        np.testing.assert_allclose(col(e, "y"), want, atol=1e-12)

    def test_documented_packing_roundtrip(self):
        e = env(
            "nfft = 64; cplen = 16; nSym = 10;"
            "nullIdx = [1:6 33 60:64]';"
            "pilotIdx = [12 26 40 54]';"
            "nd = nfft - length(nullIdx) - length(pilotIdx);"
            "rng(7); data = randn(nd, nSym) + 1i*randn(nd, nSym);"
            "pilots = repmat(pskmod((0:3).', 4), 1, nSym);"
            "y = ofdmmod(data, nfft, cplen, nullIdx, pilotIdx,"
            "            pilots);"
            "[x, rp] = ofdmdemod(y, nfft, cplen, cplen, nullIdx,"
            "                    pilotIdx);"
            "sz = size(y)")
        self.assertEqual(tuple(np.asarray(e["sz"]).ravel()),
                         (800.0, 1.0))
        np.testing.assert_allclose(np.asarray(e["x"], complex),
                                   np.asarray(e["data"], complex),
                                   atol=1e-10)
        np.testing.assert_allclose(np.asarray(e["rp"], complex),
                                   np.asarray(e["pilots"], complex),
                                   atol=1e-10)

    def test_varying_cplen_roundtrip(self):
        # Documented ofdmdemod example shape: nfft=64,
        # cplen=[16 32], two symbols.
        e = env(
            "rng(3); data = randn(64,2) + 1i*randn(64,2);"
            "y = ofdmmod(data, 64, [16 32]);"
            "x = ofdmdemod(y, 64, [16 32]); n = length(y)")
        self.assertEqual(float(np.asarray(e["n"]).ravel()[0]),
                         64 * 2 + 48)
        np.testing.assert_allclose(np.asarray(e["x"], complex),
                                   np.asarray(e["data"], complex),
                                   atol=1e-10)

    def test_null_only_and_default_offset(self):
        e = env(
            "rng(5); data = randn(6,3) + 1i*randn(6,3);"
            "y = ofdmmod(data, 8, 2, [1;5]);"
            "x = ofdmdemod(y, 8, 2, [], [1;5])")
        np.testing.assert_allclose(np.asarray(e["x"], complex),
                                   np.asarray(e["data"], complex),
                                   atol=1e-10)

    def test_oversampling_dc_and_roundtrip(self):
        e = env(
            "x = zeros(8,1); x(5) = 8;"
            "y = ofdmmod(x, 8, 2, 'OversamplingFactor', 2);"
            "rng(11); data = randn(12,2) + 1i*randn(12,2);"
            "y2 = ofdmmod(data, 12, 3, 'OversamplingFactor', 4/3);"
            "x2 = ofdmdemod(y2, 12, 3, [], [],"
            "               'OversamplingFactor', 4/3);"
            "n2 = length(y2)")
        np.testing.assert_allclose(col(e, "y"), np.ones(20),
                                   atol=1e-12)
        self.assertEqual(float(np.asarray(e["n2"]).ravel()[0]),
                         2 * (16 + 4))
        np.testing.assert_allclose(np.asarray(e["x2"], complex),
                                   np.asarray(e["data"], complex),
                                   atol=1e-10)

    def test_symbol_offset_phase_rotation(self):
        e = env(
            "x = zeros(8,1); x(8) = 8;"
            "y = ofdmmod(x, 8, 2);"
            "z = ofdmdemod(y, 8, 2, 1)")
        want = np.zeros(8, dtype=complex)
        want[7] = 8 * np.exp(-2j * np.pi * 3 / 8)
        np.testing.assert_allclose(col(e, "z"), want, atol=1e-10)

    def test_two_antennas(self):
        e = env(
            "rng(13); data = randn(8,2,2) + 1i*randn(8,2,2);"
            "y = ofdmmod(data, 8, 2);"
            "x = ofdmdemod(y, 8, 2); sz = size(y)")
        self.assertEqual(tuple(np.asarray(e["sz"]).ravel()),
                         (20.0, 2.0))
        np.testing.assert_allclose(np.asarray(e["x"], complex),
                                   np.asarray(e["data"], complex),
                                   atol=1e-10)

    def test_errors(self):
        bad = [
            "y = ofdmmod(zeros(4,1), 4, 1)",          # nfft < 8
            "y = ofdmmod(zeros(7,1), 8, 2)",          # rows
            "y = ofdmmod(zeros(6,1), 8, 2, [1;1])",   # dup null
            "y = ofdmmod(zeros(6,1), 8, 2, [1;9])",   # null range
            "y = ofdmmod(zeros(5,1), 8, 2, [1;2], [2;3],"
            "            ones(2,1))",                  # overlap
            "y = ofdmmod(zeros(8,1), 8, 9)",          # cplen > nfft
            "y = ofdmmod(zeros(8,2), 8, [2 2 2])",    # cplen len
            "y = ofdmmod(zeros(8,1), 8, 2,"
            "            'OversamplingFactor', 4/3)",  # noninteger
            "x = ofdmdemod(zeros(11,1), 8, 2)",       # length
            "x = ofdmdemod(zeros(10,1), 8, 2, 3)",    # offset > cp
            "y = ofdmmod(zeros(8,1), 8, 2, 'Bogus', 2)",
        ]
        for src in bad:
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
