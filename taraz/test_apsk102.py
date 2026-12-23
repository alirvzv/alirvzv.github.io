#!/usr/bin/env python3
"""Guard for Plan-2 step 102: APSK modulation/demodulation.

apskmod and apskdemod were both undefined, so the documented
MathWorks APSK workflows died at the first call even though
pskmod/qammod/awgn (steps 92-93) and OFDM (step 101) existed.

Witnesses are documented or hand-known facts, not the
implementation: M lists constellation points per ring (each a
multiple of four, sum a power of two), radii increase outward,
and the default phase offset is pi./M, so for M=[4 12],
radii=[1 2] the inner points sit at radius 1, angles
pi/4 + k*pi/2, and the outer at radius 2, angles
pi/12 + k*pi/6.  The documented default contourwise-gray
mapping for [4 12] assigns labels
[0 4 12 8 1 3 2 6 7 5 13 15 14 10 11 9] to those points in
counter-clockwise ring order, so apskmod(0:15, ...) is known
exactly, and every ring's labels in angular order (wrap
included) differ by one bit.  With equal rings the default
'gray' mapping also makes radially adjacent labels differ by
one bit.  The documented 64-APSK custom-mapping example
(M=[8 12 16 28], radii=[0.5 1 1.3 2], cmap=0:63, bit input)
must round-trip exactly, as must the documented 32-APSK
soft-bit shape (M=[16 16], radii=[0.6 1.2]): at an exact
constellation point the approxllr/llr signs reproduce the
hard bits, with approxllr the difference of the nearest
squared distances to the bit-1 and bit-0 points over the
noise variance.  Unscaled mean power for [4 12]/[1 2] is
(4*1+12*4)/16 = 3.25; UnitAveragePower makes it 1.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def col(e, name):
    return np.asarray(e[name], dtype=complex).ravel(order="F")


def ring_labels(pts, radius):
    """Labels (symbol values) on one ring, angular order."""
    idx = [s for s, p in enumerate(pts)
           if abs(abs(p) - radius) < 1e-9]
    idx.sort(key=lambda s: np.angle(pts[s]) % (2 * np.pi))
    return idx


def one_bit_apart(labels):
    n = len(labels)
    return all(bin(labels[i] ^ labels[(i + 1) % n]).count("1")
               == 1 for i in range(n))


class TestApskMod(unittest.TestCase):
    def test_documented_contourwise_mapping_4_12(self):
        e = env("y = apskmod(0:15, [4 12], [1 2])")
        cmap = [0, 4, 12, 8, 1, 3, 2, 6, 7, 5, 13, 15, 14,
                10, 11, 9]
        pts = np.concatenate([
            np.exp(1j * (np.pi / 4
                         + np.arange(4) * np.pi / 2)),
            2 * np.exp(1j * (np.pi / 12
                             + np.arange(12) * np.pi / 6))])
        want = np.empty(16, dtype=complex)
        for pos, label in enumerate(cmap):
            want[label] = pts[pos]
        np.testing.assert_allclose(col(e, "y"), want,
                                   atol=1e-12)

    def test_contourwise_gray_adjacency_64(self):
        e = env("y = apskmod(0:63, [8 12 16 28],"
                " [0.5 1 1.3 2])")
        pts = col(e, "y")
        for radius, count in ((0.5, 8), (1.0, 12),
                              (1.3, 16), (2.0, 28)):
            labels = ring_labels(pts, radius)
            self.assertEqual(len(labels), count)
            self.assertTrue(one_bit_apart(labels),
                            (radius, labels))

    def test_gray_equal_rings_radial_adjacency(self):
        e = env("y = apskmod(0:15, [8 8], [1 2])")
        pts = col(e, "y")
        inner = ring_labels(pts, 1.0)
        outer = ring_labels(pts, 2.0)
        self.assertTrue(one_bit_apart(inner))
        self.assertTrue(one_bit_apart(outer))
        for a, b in zip(inner, outer):
            self.assertEqual(bin(a ^ b).count("1"), 1)

    def test_custom_mapping_and_phaseoffset(self):
        e = env("y = apskmod([0 4 1 7], [4 12], [1 2],"
                " [0 0], 'SymbolMapping', 0:15)")
        want = np.array([1, 2, 1j, 2j], dtype=complex)
        np.testing.assert_allclose(col(e, "y"), want,
                                   atol=1e-12)

    def test_unit_average_power(self):
        e = env("y = apskmod(0:15, [4 12], [1 2]);"
                "z = apskmod(0:15, [4 12], [1 2],"
                " 'UnitAveragePower', true);"
                "w = apskdemod(z, [4 12], [1 2],"
                " 'UnitAveragePower', true)")
        self.assertAlmostEqual(
            float(np.mean(np.abs(col(e, "y")) ** 2)), 3.25)
        self.assertAlmostEqual(
            float(np.mean(np.abs(col(e, "z")) ** 2)), 1.0)
        np.testing.assert_allclose(
            np.asarray(e["w"], float).ravel(),
            np.arange(16.0))

    def test_documented_64_custom_bit_roundtrip(self):
        e = env(
            "M = [8 12 16 28]; radii = [0.5 1 1.3 2];"
            "rng(9); x = randi([0 1], 600, 1);"
            "y = apskmod(x, M, radii, 'SymbolMapping',"
            " 0:63, 'InputType', 'bit');"
            "z = apskdemod(y, M, radii, 'SymbolMapping',"
            " 0:63, 'OutputType', 'bit'); n = length(y)")
        self.assertEqual(float(np.asarray(e["n"]).ravel()[0]),
                         100.0)
        np.testing.assert_allclose(
            np.asarray(e["z"], float),
            np.asarray(e["x"], float))

    def test_integer_roundtrip_matrix(self):
        e = env("x = [0 5 15; 3 9 12];"
                "y = apskmod(x, [4 12], [1 2]);"
                "z = apskdemod(y, [4 12], [1 2])")
        np.testing.assert_allclose(np.asarray(e["z"], float),
                                   np.asarray(e["x"], float))

    def test_soft_bits_documented_32(self):
        e = env(
            "M = [16 16]; radii = [0.6 1.2];"
            "ref = apskmod(0:31, M, radii);"
            "y = ref(14);"
            "a = apskdemod(y, M, radii, 'OutputType',"
            " 'approxllr', 'NoiseVariance', 0.25);"
            "l = apskdemod(y, M, radii, 'OutputType',"
            " 'llr', 'NoiseVariance', 0.25);"
            "b = apskdemod(y, M, radii, 'OutputType',"
            " 'bit')")
        pts = col(e, "ref")
        y = pts[13]
        want = []
        for bit in range(4, -1, -1):
            d = [abs(y - pts[s]) ** 2 for s in range(32)]
            d0 = min(d[s] for s in range(32)
                     if not (s >> bit) & 1)
            d1 = min(d[s] for s in range(32)
                     if (s >> bit) & 1)
            want.append((d1 - d0) / 0.25)
        np.testing.assert_allclose(
            np.asarray(e["a"], float).ravel(), want,
            rtol=1e-9, atol=1e-9)
        hard = np.asarray(e["b"], float).ravel()
        np.testing.assert_allclose(
            hard, [float((13 >> bit) & 1)
                   for bit in range(4, -1, -1)])
        llr = np.asarray(e["l"], float).ravel()
        self.assertTrue(np.all((llr > 0) == (hard == 0)))

    def test_bit_columns_are_channels(self):
        e = env("x = [0 1; 1 0; 1 1; 0 0];"
                "y = apskmod(x, [4 12], [1 2],"
                " 'InputType', 'bit');"
                "z = apskdemod(y, [4 12], [1 2],"
                " 'OutputType', 'bit'); sz = size(y)")
        self.assertEqual(tuple(np.asarray(e["sz"]).ravel()),
                         (1.0, 2.0))
        np.testing.assert_allclose(np.asarray(e["z"], float),
                                   np.asarray(e["x"], float))

    def test_errors(self):
        bad = [
            "y = apskmod(0, 16, 1)",               # one ring
            "y = apskmod(0, [6 10], [1 2])",       # not mult 4
            "y = apskmod(0, [4 8], [1 2])",        # sum not 2^k
            "y = apskmod(0, [4 12], [2 1])",       # radii order
            "y = apskmod(0, [4 12], [1 2 3])",     # radii len
            "y = apskmod(0, [4 12], [1 2], 0)",    # scalar phase
            "y = apskmod(0, [4 12], [1 2],"
            " 'SymbolMapping', 'gray')",           # gray unequal
            "y = apskmod(0, [4 12], [1 2],"
            " 'SymbolMapping', [0:14 14])",        # not a perm
            "y = apskmod(16, [4 12], [1 2])",      # symbol range
            "y = apskmod([0;1;1], [4 12], [1 2],"
            " 'InputType', 'bit')",                # bit count
            "z = apskdemod(1, [4 12], [1 2],"
            " 'OutputType', 'llr', 'NoiseVariance', 0)",
            "y = apskmod(0, [4 12], [1 2], 'Bogus', 1)",
            "y = apskmod(0, [4 12], [1 2],"
            " 'PlotConstellation', true)",
        ]
        for src in bad:
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
