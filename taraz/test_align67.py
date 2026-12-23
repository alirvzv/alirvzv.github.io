#!/usr/bin/env python3
"""Guard for Plan-2 step 67: signal alignment and similarity.

finddelay, alignsignals, dtw, edr and findsignal were all
undefined, so a real MATLAB script estimating the delay
between two sensor channels, warping two recordings onto a
common time base, or locating a known pattern inside a longer
recording died at the first call.  Definitions follow the
MathWorks documentation: the delay is positive when y is
delayed with respect to x and is estimated by
cross-correlation over lags -maxlag..maxlag; alignsignals
delays the earlier signal by prepending zeros (or truncates
to the original lengths); dtw repeats samples of either
signal so the sum of per-point distances (euclidean by
default, absolute, squared or symmkl) is smallest, with an
optional maxsamp band around the straight-line fit; edr
counts insertions, deletions and substitutions where samples
match when their distance is within tol; findsignal slides
the search signal over the data minimising the squared
distance by default, with Metric, MaxNumSegments,
MaxDistance, TimeAlignment fixed/dtw/edr, EDRTolerance and
local Normalization center/power/zscore options.

Witnesses are hand-computed: [0 0 1 2 3] is [1 2 3] delayed
by 2; dtw([1 2 3], [1 2 2 3]) is 0 on the path
ix = [1 2 2 3], iy = [1 2 3 4]; the matrix points (0,0),(3,0)
against (0,0),(0,4) give euclidean 5 and absolute 7 on the
diagonal; edr([1 2 3], [1 3], 0.5) is one deletion;
findsignal locates [2 3] inside [0 1 2 3 2 1] at samples
3..4 with distance 0, and with dtw stretching locates
[1 2 3] inside [0 1 1 2 3 0] at samples 3..5 (the exact
segment; the stretched 2..5 also has distance 0).
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def col(e, name):
    return np.asarray(e[name], dtype=float).ravel()


def scalar(e, name):
    return float(col(e, name)[0])


class TestFindDelay(unittest.TestCase):
    def test_positive_and_negative(self):
        e = env("d = finddelay([1 2 3], [0 0 1 2 3]);"
                "r = finddelay([0 0 1 2 3], [1 2 3]);"
                "z = finddelay([1 2 3], [1 2 3]);")
        self.assertEqual(scalar(e, "d"), 2)
        self.assertEqual(scalar(e, "r"), -2)
        self.assertEqual(scalar(e, "z"), 0)

    def test_maxlag_caps_search(self):
        e = env("d = finddelay([1 2 3 4], [0 0 0 1 2 3 4], 2);")
        self.assertEqual(scalar(e, "d"), 2)

    def test_matrix_columns(self):
        # Impulse columns: column 1 of Y is column 1 of X
        # delayed by 1; column 2 is column 2 of X advanced
        # by 1.  (A truncated ramp would correlate best at
        # lag 0, so impulses are the honest witness.)
        e = env("X = [1 0; 0 1; 0 0; 0 0];"
                "Y = [0 1; 1 0; 0 0; 0 0];"
                "d = finddelay(X, Y);")
        self.assertTrue(np.allclose(col(e, "d"), [1, -1]))


class TestAlignSignals(unittest.TestCase):
    def test_prepend_zeros(self):
        e = env("[xa, ya, d] = alignsignals([1 2 3],"
                " [0 0 1 2 3]);")
        self.assertEqual(scalar(e, "d"), 2)
        self.assertTrue(np.allclose(col(e, "xa"),
                                    [0, 0, 1, 2, 3]))
        self.assertTrue(np.allclose(col(e, "ya"),
                                    [0, 0, 1, 2, 3]))

    def test_truncate_keeps_lengths(self):
        e = env("[xa, ya, d] = alignsignals([1 2 3 4],"
                " [0 0 1 2 3 4], [], 'truncate');")
        self.assertEqual(scalar(e, "d"), 2)
        self.assertTrue(np.allclose(col(e, "xa"),
                                    [0, 0, 1, 2]))
        self.assertTrue(np.allclose(col(e, "ya"),
                                    [0, 0, 1, 2, 3, 4]))

    def test_column_orientation_kept(self):
        e = env("[xa, ya] = alignsignals([1; 2; 3],"
                " [0; 1; 2; 3]);")
        self.assertEqual(np.asarray(e["xa"]).shape, (4, 1))
        self.assertEqual(np.asarray(e["ya"]).shape, (4, 1))


class TestDtw(unittest.TestCase):
    def test_zero_distance_path(self):
        e = env("[d, ix, iy] = dtw([1 2 3], [1 2 2 3]);")
        self.assertEqual(scalar(e, "d"), 0)
        self.assertTrue(np.allclose(col(e, "ix"), [1, 2, 2, 3]))
        self.assertTrue(np.allclose(col(e, "iy"), [1, 2, 3, 4]))

    def test_metrics_on_matrix_points(self):
        e = env("x = [0 3; 0 0]; y = [0 0; 0 4];"
                "de = dtw(x, y);"
                "da = dtw(x, y, 'absolute');"
                "ds = dtw(x, y, 'squared');")
        self.assertAlmostEqual(scalar(e, "de"), 5.0)
        self.assertAlmostEqual(scalar(e, "da"), 7.0)
        self.assertAlmostEqual(scalar(e, "ds"), 25.0)

    def test_maxsamp_zero_forces_diagonal(self):
        e = env("d0 = dtw([0 10 0], [0 0 10], 0);"
                "df = dtw([0 10 0], [0 0 10]);")
        self.assertAlmostEqual(scalar(e, "d0"), 20.0)
        self.assertAlmostEqual(scalar(e, "df"), 10.0)

    def test_symmkl_identical_is_zero(self):
        e = env("d = dtw([1 2 4], [1 2 4], 'symmkl');"
                "e2 = dtw([1], [2], 'symmkl');")
        self.assertAlmostEqual(scalar(e, "d"), 0.0)
        # (1-2)*log(1/2) = log 2.
        self.assertAlmostEqual(scalar(e, "e2"), np.log(2))


class TestEdr(unittest.TestCase):
    def test_substitution_and_deletion(self):
        e = env("a = edr([1 2 3], [1 2 4], 0.5);"
                "b = edr([1 2 3], [1 3], 0.5);"
                "c = edr([1 2 3], [1.1 2.1 2.9], 0.5);")
        self.assertEqual(scalar(e, "a"), 1)
        self.assertEqual(scalar(e, "b"), 1)
        self.assertEqual(scalar(e, "c"), 0)

    def test_path_endpoints(self):
        e = env("[d, ix, iy] = edr([1 2 3], [1 2 4], 0.5);")
        self.assertEqual(col(e, "ix")[0], 1)
        self.assertEqual(col(e, "ix")[-1], 3)
        self.assertEqual(col(e, "iy")[0], 1)
        self.assertEqual(col(e, "iy")[-1], 3)
        self.assertEqual(len(col(e, "ix")), len(col(e, "iy")))


class TestFindSignal(unittest.TestCase):
    def test_exact_segment(self):
        e = env("[i, j, d] = findsignal([0 1 2 3 2 1],"
                " [2 3]);")
        self.assertEqual(scalar(e, "i"), 3)
        self.assertEqual(scalar(e, "j"), 4)
        self.assertEqual(scalar(e, "d"), 0)

    def test_absolute_metric(self):
        # Segments [0 10] and [10 0] against [0 0]: squared
        # distance 100 each; absolute 10 each.  [10] alone is
        # not a segment: length is fixed at 2.
        e = env("[i, j, d] = findsignal([0 10 0], [0 0],"
                " 'Metric', 'absolute');")
        self.assertEqual(scalar(e, "d"), 10)
        self.assertEqual(scalar(e, "j") - scalar(e, "i"), 1)

    def test_max_num_segments(self):
        e = env("[i, j, d] = findsignal([2 3 0 2 3], [2 3],"
                " 'MaxNumSegments', 2);")
        self.assertTrue(np.allclose(col(e, "i"), [1, 4]))
        self.assertTrue(np.allclose(col(e, "j"), [2, 5]))
        self.assertTrue(np.allclose(col(e, "d"), [0, 0]))

    def test_max_distance_filters(self):
        e = env("[i, j, d] = findsignal([2 3 0 9 9], [2 3],"
                " 'MaxDistance', 0.5);")
        self.assertTrue(np.allclose(col(e, "i"), [1]))
        self.assertTrue(np.allclose(col(e, "d"), [0]))

    def test_dtw_stretch(self):
        e = env("[i, j, d] = findsignal([0 1 1 2 3 0],"
                " [1 2 3], 'TimeAlignment', 'dtw');")
        self.assertEqual(scalar(e, "i"), 3)
        self.assertEqual(scalar(e, "j"), 5)
        self.assertEqual(scalar(e, "d"), 0)

    def test_edr_outlier(self):
        e = env("[i, j, d] = findsignal([0 1 100 3],"
                " [1 2 3], 'TimeAlignment', 'edr',"
                " 'EDRTolerance', 0.5);")
        self.assertEqual(scalar(e, "i"), 2)
        self.assertEqual(scalar(e, "j"), 4)
        self.assertEqual(scalar(e, "d"), 1)

    def test_center_normalization(self):
        # Data [11 12 13] is signal [1 2 3] plus 10; with a
        # window covering each whole array, centering removes
        # the offset and the distance is zero (300 without).
        e = env("[i, j, d] = findsignal([11 12 13],"
                " [1 2 3], 'Normalization', 'center',"
                " 'NormalizationLength', 3);"
                "[i2, j2, d2] = findsignal([11 12 13],"
                " [1 2 3]);")
        self.assertEqual(scalar(e, "i"), 1)
        self.assertEqual(scalar(e, "j"), 3)
        self.assertEqual(scalar(e, "d2"), 300)
        self.assertAlmostEqual(scalar(e, "d"), 0.0, places=9)

    def test_matrix_columns(self):
        e = env("data = [0 1 2 3; 0 0 1 1];"
                "sig = [2 3; 1 1];"
                "[i, j, d] = findsignal(data, sig);")
        self.assertEqual(scalar(e, "i"), 3)
        self.assertEqual(scalar(e, "j"), 4)
        self.assertEqual(scalar(e, "d"), 0)

    def test_errors_are_named(self):
        with self.assertRaises(EvalError):
            env("d = dtw([1 2], [1 2], 'nosuchmetric');")
        with self.assertRaises(EvalError):
            env("[i, j] = findsignal([1 2], [1 2 3 4]);")


if __name__ == "__main__":
    unittest.main()
