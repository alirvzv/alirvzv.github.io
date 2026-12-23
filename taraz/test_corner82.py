#!/usr/bin/env python3
"""Guard for Plan-2 step 82: corner detection and matching.

corner, detectHarrisFeatures, detectMinEigenFeatures,
detectFASTFeatures, extractFeatures and matchFeatures were
all undefined, so the documented MATLAB workflow (detect
corners, extract neighbourhood descriptors, match them
between two images) died at the first call, even though
edge, imgradientxy and fitgeotrans existed.

Witnesses are hand-computed from the documented
definitions.  A white square rows/cols 6:16 on black has
its four corners at [x y] = (6,6), (16,6), (6,16),
(16,16): the Harris response det(M) - 0.04*trace(M)^2
(FilterSize 5, sigma FilterSize/3) peaks exactly there,
the minimum eigenvalue with FilterSize 3 does too, and
FAST (MinContrast 0.2) sees an 11-pixel darker arc on the
radius-3 circle at each corner against 9 or 10 beside it.
corner defaults to Harris, at most 200 corners,
QualityLevel 0.01 and SensitivityFactor 0.04.  A constant
image and a straight edge have no corners.  ROI restricts
detection to [x y width height].  extractFeatures with
Method 'Block' (BlockSize 11 default) returns only points
whose block lies fully inside the image, each descriptor
the mean-removed, unit-norm patch; in Taraz the corner
struct takes the same Block descriptor (FREAK is not
implemented and is rejected by name).  matchFeatures
normalises rows to unit vectors, SSD range [0,4] and SAD
[0, 2*sqrt(N)], MatchThreshold default 1.0 percent of
that range for nonbinary features, MaxRatio default 0.6
rejecting ambiguous matches, Unique false by default.
"""
import unittest

import numpy as np

from mr import EvalError, run_source

SQUARE = "I = zeros(21); I(6:16, 6:16) = 1;"
CORNERS = {(6.0, 6.0), (16.0, 6.0), (6.0, 16.0),
           (16.0, 16.0)}


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


def locs(e, name="P"):
    return {(float(x), float(y))
            for x, y in arr(e, name)}


class TestCorner(unittest.TestCase):
    def test_harris_square_corners(self):
        e = env(SQUARE + "pts = detectHarrisFeatures(I);"
                "P = pts.Location; M = pts.Metric;"
                "n = pts.Count;")
        self.assertEqual(locs(e), CORNERS)
        self.assertEqual(float(arr(e, "n")), 4.0)
        m = arr(e, "M").ravel()
        self.assertEqual(m.size, 4)
        self.assertTrue(np.all(m > 0))
        self.assertTrue(np.all(np.diff(m) <= 0))

    def test_min_eigen_and_fast(self):
        e = env(SQUARE
                + "a = detectMinEigenFeatures(I,"
                " 'FilterSize', 3); P = a.Location;"
                "b = detectFASTFeatures(I);"
                "Q = b.Location; nb = b.Count;")
        self.assertEqual(locs(e), CORNERS)
        self.assertEqual(locs(e, "Q"), CORNERS)
        self.assertEqual(float(arr(e, "nb")), 4.0)

    def test_corner_legacy_forms(self):
        e = env(SQUARE + "P = corner(I);"
                "Q = corner(I, 'MinimumEigenvalue', 2,"
                " 'FilterSize', 3);"
                "R = corner(I, 2);")
        self.assertEqual(locs(e), CORNERS)
        self.assertEqual(arr(e, "Q").shape, (2, 2))
        self.assertTrue(locs(e, "Q") <= CORNERS)
        self.assertEqual(arr(e, "R").shape, (2, 2))
        self.assertTrue(locs(e, "R") <= CORNERS)

    def test_no_corners_flat_and_edge(self):
        e = env("a = detectHarrisFeatures(ones(15));"
                "na = a.Count; Pa = a.Location;"
                "I = zeros(21); I(:, 11:21) = 1;"
                "b = detectHarrisFeatures(I); nb = b.Count;"
                "c = detectFASTFeatures(I); nc = c.Count;"
                "d = detectMinEigenFeatures(I);"
                "nd = d.Count;")
        for name in ("na", "nb", "nc", "nd"):
            self.assertEqual(float(arr(e, name)), 0.0, name)
        self.assertEqual(arr(e, "Pa").shape, (0, 2))

    def test_roi_and_quality(self):
        e = env(SQUARE
                + "a = detectHarrisFeatures(I,"
                " 'ROI', [1 1 11 11]); P = a.Location;"
                "b = detectHarrisFeatures(I,"
                " 'MinQuality', 0.99); Q = b.Location;")
        self.assertEqual(locs(e), {(6.0, 6.0)})
        self.assertEqual(locs(e, "Q"), CORNERS)

    def test_fast_min_contrast(self):
        # Grey square 0.15 on black: below the default
        # MinContrast 0.2, above 0.1.
        e = env("I = zeros(21); I(6:16, 6:16) = 0.15;"
                "a = detectFASTFeatures(I); na = a.Count;"
                "b = detectFASTFeatures(I,"
                " 'MinContrast', 0.1); P = b.Location;")
        self.assertEqual(float(arr(e, "na")), 0.0)
        self.assertEqual(locs(e), CORNERS)


class TestExtractMatch(unittest.TestCase):
    def test_block_descriptor_and_border(self):
        e = env(SQUARE
                + "[F, V] = extractFeatures(I,"
                " [6 6; 16 16; 2 2], 'Method', 'Block',"
                " 'BlockSize', 5);")
        self.assertTrue(np.allclose(arr(e, "V"),
                                    [[6, 6], [16, 16]]))
        f = arr(e, "F")
        self.assertEqual(f.shape, (2, 25))
        self.assertTrue(np.allclose(
            np.linalg.norm(f, axis=1), 1.0))
        self.assertTrue(np.allclose(f.mean(axis=1), 0.0,
                                    atol=1e-12))

    def test_extract_from_corner_struct(self):
        e = env(SQUARE + "pts = detectHarrisFeatures(I);"
                "[F, V] = extractFeatures(I, pts);"
                "P = V.Location; n = V.Count;")
        self.assertEqual(arr(e, "F").shape, (4, 121))
        self.assertEqual(locs(e), CORNERS)
        self.assertEqual(float(arr(e, "n")), 4.0)

    def test_shifted_square_matches(self):
        e = env(SQUARE
                + "J = zeros(25); J(8:18, 9:19) = 1;"
                "p1 = detectHarrisFeatures(I);"
                "p2 = detectHarrisFeatures(J);"
                "[f1, v1] = extractFeatures(I, p1);"
                "[f2, v2] = extractFeatures(J, p2);"
                "[pairs, metric] = matchFeatures(f1, f2);"
                "A = v1.Location; B = v2.Location;")
        pairs = arr(e, "pairs").astype(int)
        self.assertEqual(pairs.shape, (4, 2))
        a = arr(e, "A")
        b = arr(e, "B")
        for i, j in pairs:
            self.assertTrue(np.allclose(
                b[j - 1] - a[i - 1], [3, 2]))
        self.assertTrue(np.allclose(arr(e, "metric"), 0.0,
                                    atol=1e-12))

    def test_match_threshold_ratio_unique(self):
        # Row 1 of F1 is identical to row 2 of F2 (SSD 0
        # after unit normalisation); row 2 of F1 is
        # equidistant to both F2 rows, so MaxRatio 0.6
        # rejects it, and a tight MatchThreshold keeps
        # only the exact match.
        e = env("F1 = [1 0; 1 1]; F2 = [0 1; 1 0];"
                "[pairs, metric] = matchFeatures(F1, F2);"
                "q = matchFeatures(F1, F2, 'MaxRatio', 1,"
                " 'MatchThreshold', 100);"
                "r = matchFeatures([1 0; 2 0], F2,"
                " 'Unique', true, 'MatchThreshold', 100);")
        self.assertTrue(np.allclose(arr(e, "pairs"),
                                    [[1, 2]]))
        self.assertTrue(np.allclose(arr(e, "metric"), 0.0))
        self.assertEqual(arr(e, "q").shape, (2, 2))
        self.assertEqual(arr(e, "r").shape, (1, 2))

    def test_match_sad_metric(self):
        e = env("[pairs, metric] = matchFeatures("
                "[1 0], [0 1; 1 0], 'Metric', 'SAD');")
        self.assertTrue(np.allclose(arr(e, "pairs"),
                                    [[1, 2]]))
        self.assertTrue(np.allclose(arr(e, "metric"), 0.0))

    def test_errors(self):
        for src in (
                SQUARE + "p = detectHarrisFeatures(I,"
                " 'FilterSize', 4);",
                SQUARE + "p = detectHarrisFeatures(I,"
                " 'MinQuality', 2);",
                SQUARE + "p = detectFASTFeatures(I,"
                " 'MinContrast', 0);",
                SQUARE + "C = corner(I, 'FAST');",
                SQUARE + "[F, V] = extractFeatures(I,"
                " [6 6], 'Method', 'FREAK');",
                SQUARE + "[F, V] = extractFeatures(I,"
                " [6 6], 'BlockSize', 4);",
                "p = matchFeatures([1 0], [1 0 0]);",
                "p = matchFeatures([1 0], [1 0],"
                " 'MaxRatio', 0);"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
