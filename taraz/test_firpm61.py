#!/usr/bin/env python3
"""Guard for Plan-2 step 61: equiripple FIR design and friends.

firpm, firpmord, fir2, kaiserord, chebwin and the dB conversion
family mag2db/db2mag/pow2db/db2pow were undefined, so a real
MATLAB script designing an equiripple filter (the standard
firpmord -> firpm workflow), a frequency-sampling filter with
fir2, sizing a Kaiser design with kaiserord, windowing with
chebwin, or converting a magnitude spec to dB died at the first
such call.  Witnesses are hand-computed or spec-based: the
firpm lowpass ripple is equiripple and beats firls of the same
order in maximum band error; firpmord's returned order, fed to
firpm, meets the stated deviations on a dense grid; kaiserord's
beta follows Kaiser's published piecewise formula and the
fir1/Kaiser design it sizes meets the deviations; fir2 of a
flat magnitude is a centred delta; chebwin is symmetric with
unit centre; mag2db(10) is 20 and pow2db(100) is 20.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def col(e, name):
    return np.asarray(e[name]).ravel()


def band_error(b, bands, desired):
    """Max |signed amplitude - desired| per band on a dense grid;
    desired is piecewise linear between the band-edge pairs."""
    n = len(b) - 1
    errs = []
    for i in range(0, len(bands), 2):
        f = np.linspace(bands[i], bands[i + 1], 4001)
        w = np.pi * f
        h = np.exp(-1j * np.outer(w, np.arange(len(b)))) @ b
        amp = np.real(np.exp(1j * w * n / 2) * h)
        want = np.interp(f, bands, desired)
        errs.append(np.max(np.abs(amp - want)))
    return errs


class TestFirpm(unittest.TestCase):
    def test_lowpass_equiripple_beats_firls(self):
        e = env("b = firpm(30, [0 0.4 0.6 1], [1 1 0 0]);"
                "c = firls(30, [0 0.4 0.6 1], [1 1 0 0]);")
        b, c = col(e, "b"), col(e, "c")
        self.assertEqual(len(b), 31)
        self.assertTrue(np.allclose(b, b[::-1], atol=1e-12))
        eb = band_error(b, [0, 0.4, 0.6, 1], [1, 1, 0, 0])
        ec = band_error(c, [0, 0.4, 0.6, 1], [1, 1, 0, 0])
        # equiripple: passband and stopband errors nearly equal,
        # and the minimax error beats the least-squares design
        self.assertAlmostEqual(eb[0], eb[1], delta=0.2 * eb[0])
        self.assertLess(max(eb), max(ec))
        self.assertLess(max(eb), 0.002)

    def test_weighted_bands(self):
        e = env("b = firpm(30, [0 0.4 0.6 1], [1 1 0 0], [10 1]);")
        eb = band_error(col(e, "b"), [0, 0.4, 0.6, 1], [1, 1, 0, 0])
        # weight 10 on the passband: its error is ~1/10 of stopband
        self.assertAlmostEqual(eb[0] * 10, eb[1], delta=0.3 * eb[1])

    def test_sloped_desired(self):
        e = env("b = firpm(20, [0 1], [0 1]);")
        eb = band_error(col(e, "b"), [0, 1], [0, 1])
        self.assertLess(eb[0], 0.01)

    def test_hilbert_and_differentiator(self):
        e = env("h = firpm(30, [0.05 0.95], [1 1], 'hilbert');"
                "d = firpm(30, [0 0.9], [0 0.9*pi],"
                " 'differentiator');")
        h, d = col(e, "h"), col(e, "d")
        self.assertTrue(np.allclose(h, -h[::-1], atol=1e-12))
        self.assertTrue(np.allclose(d, -d[::-1], atol=1e-12))
        self.assertAlmostEqual(h[15], 0.0, places=12)
        w = np.linspace(0.2, 2.8, 27)
        hd = np.exp(-1j * np.outer(w, np.arange(len(d)))) @ d
        self.assertTrue(np.allclose(np.abs(hd) / w, 1.0, atol=0.01))

    def test_errors(self):
        for src in ("b = firpm(10, [0 0.5], [1 1 0]);",
                    "b = firpm(10, [0 1.5], [1 0]);",
                    "b = firpm(10, [0 1], [1 1], [1 1]);",
                    "b = firpm(10, [0 1], [1 1], 'bogus');"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


class TestFirpmord(unittest.TestCase):
    def test_order_meets_deviations(self):
        e = env("[n, fo, ao, w] = firpmord([0.4 0.5], [1 0],"
                " [0.01 0.1]); b = firpm(n, fo, ao, w);")
        self.assertTrue(np.allclose(col(e, "fo"),
                                    [0, 0.4, 0.5, 1]))
        self.assertTrue(np.allclose(col(e, "ao"), [1, 1, 0, 0]))
        self.assertTrue(np.allclose(col(e, "w"), [10, 1]))
        eb = band_error(col(e, "b"), [0, 0.4, 0.5, 1],
                        [1, 1, 0, 0])
        self.assertLessEqual(eb[0], 0.01)
        self.assertLessEqual(eb[1], 0.1)

    def test_fs_and_cell(self):
        e = env("c = firpmord([400 500], [1 0], [0.01 0.1],"
                " 2000, 'cell'); b = firpm(c{:});"
                "[n, fo, ao, w] = firpmord([400 500], [1 0],"
                " [0.01 0.1], 2000);")
        self.assertTrue(np.allclose(col(e, "fo"),
                                    [0, 0.4, 0.5, 1]))
        eb = band_error(col(e, "b"), [0, 0.4, 0.5, 1],
                        [1, 1, 0, 0])
        self.assertLessEqual(eb[0], 0.01)
        self.assertLessEqual(eb[1], 0.1)


class TestKaiserord(unittest.TestCase):
    def test_beta_formula_and_design_meets_dev(self):
        e = env("[n, Wn, beta, ftype] = kaiserord([0.4 0.5],"
                " [1 0], [0.01 0.1]);"
                "b = fir1(n, Wn, ftype, kaiser(n+1, beta));")
        # A = -20*log10(0.01) = 40 dB; Kaiser beta for 21<=A<=50
        want_beta = 0.5842 * 19 ** 0.4 + 0.07886 * 19
        self.assertAlmostEqual(col(e, "beta")[0], want_beta,
                               places=10)
        self.assertAlmostEqual(col(e, "Wn")[0], 0.45, places=12)
        self.assertEqual(e["ftype"], "low")
        eb = band_error(col(e, "b"), [0, 0.4, 0.5, 1],
                        [1, 1, 0, 0])
        self.assertLessEqual(eb[0], 0.01)
        self.assertLessEqual(eb[1], 0.1)

    def test_bandpass_and_cell(self):
        e = env("[n, Wn, beta, ftype] = kaiserord("
                "[0.2 0.3 0.7 0.8], [0 1 0], [0.01 0.01 0.01]);"
                "c = kaiserord([0.4 0.5], [1 0], [0.01 0.1],"
                " 'cell'); b = fir1(c{:});")
        self.assertEqual(e["ftype"], "bandpass")
        self.assertTrue(np.allclose(col(e, "Wn"), [0.25, 0.75]))
        self.assertGreater(len(col(e, "b")), 2)


class TestFir2(unittest.TestCase):
    def test_flat_is_centred_delta(self):
        e = env("b = fir2(10, [0 1], [1 1]);")
        want = np.zeros(11)
        want[5] = 1.0
        self.assertTrue(np.allclose(col(e, "b"), want, atol=1e-10))

    def test_lowpass_shape(self):
        e = env("b = fir2(30, [0 0.5 0.5 1], [1 1 0 0]);")
        b = col(e, "b")
        self.assertTrue(np.allclose(b, b[::-1], atol=1e-12))
        eb = band_error(b, [0, 0.4, 0.6, 1], [1, 1, 0, 0])
        self.assertLess(eb[0], 0.05)
        self.assertLess(eb[1], 0.05)

    def test_options_and_errors(self):
        e = env("b = fir2(10, [0 1], [2 2], 256, 10, ones(1, 11));")
        self.assertAlmostEqual(col(e, "b")[5], 2.0, places=10)
        for src in ("b = fir2(10, [0.1 1], [1 1]);",
                    "b = fir2(10, [0 1], [1]);",
                    "b = fir2(10, [0 1], [1 1], 256, 10, ones(1, 5));"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


class TestChebwin(unittest.TestCase):
    def test_symmetric_unit_centre(self):
        e = env("w = chebwin(9, 60); v = chebwin(9);"
                "u = window(@chebwin, 9, 60);")
        w = col(e, "w")
        self.assertTrue(np.allclose(w, w[::-1], atol=1e-12))
        self.assertAlmostEqual(w[4], 1.0, places=12)
        self.assertTrue(np.allclose(w, col(e, "u")))
        self.assertLess(col(e, "v")[0], w[0])  # 100 dB default

    def test_sidelobe_level(self):
        e = env("w = chebwin(65, 60);")
        spec = np.abs(np.fft.rfft(col(e, "w"), 65536))
        db = 20 * np.log10(spec / spec.max())
        # equiripple sidelobes at -60 dB outside the main lobe
        self.assertLess(db[4000:].max(), -55)
        self.assertGreater(db[4000:].max(), -65)


class TestDbConversions(unittest.TestCase):
    def test_hand_values(self):
        e = env("a = mag2db(10); b = mag2db([1 100]);"
                "c = db2mag(20); d = pow2db(100);"
                "f = db2pow(20); g = mag2db(0);")
        self.assertAlmostEqual(col(e, "a")[0], 20.0, places=12)
        self.assertTrue(np.allclose(col(e, "b"), [0, 40]))
        self.assertAlmostEqual(col(e, "c")[0], 10.0, places=12)
        self.assertAlmostEqual(col(e, "d")[0], 20.0, places=12)
        self.assertAlmostEqual(col(e, "f")[0], 100.0, places=10)
        self.assertTrue(math.isinf(col(e, "g")[0])
                        and col(e, "g")[0] < 0)

    def test_roundtrip_matrix(self):
        e = env("x = [0.5 2; 3 4]; y = db2mag(mag2db(x));"
                "z = db2pow(pow2db(x));")
        self.assertTrue(np.allclose(np.asarray(e["y"], dtype=float),
                                    [[0.5, 2], [3, 4]]))
        self.assertTrue(np.allclose(np.asarray(e["z"], dtype=float),
                                    [[0.5, 2], [3, 4]]))


if __name__ == "__main__":
    unittest.main()
