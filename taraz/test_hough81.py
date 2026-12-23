#!/usr/bin/env python3
"""Guard for Plan-2 step 81: Hough line and circle detection.

hough, houghpeaks, houghlines and imfindcircles were all
undefined, so the documented MATLAB line-detection workflow
(edge -> hough -> houghpeaks -> houghlines) and circular
Hough detection died at the first call, even though edge,
bwlabel and regionprops existed.

Witnesses are hand-computed from the documented definitions:
rho = x*cos(theta) + y*sin(theta) with the origin at the
top-left pixel centre, theta in [-90, 90) defaulting to
-90:89 and RhoResolution default 1, so a vertical line in
column 4 of a 10-by-10 image puts 10 votes in the
theta 0, rho 3 bin (the unique peak at RhoResolution 0.1), a horizontal line in row 5 peaks at theta -90,
rho -4, and the main diagonal peaks at theta -45, rho 0.
houghpeaks defaults to one peak above half the maximum and
suppresses an odd neighbourhood (smallest odd >= size(H)/50)
around each peak.  houghlines defaults FillGap 20 and
MinLength 40, so a 9-pixel segment is discarded by default
and kept at MinLength 7, and two collinear segments 3 pixels
apart merge at the default FillGap but not at FillGap 2.
imfindcircles (Sensitivity default 0.85, ObjectPolarity
default 'bright') recovers a synthetic bright disk's centre
and radius, and a dark disk only under 'dark' polarity.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestHough(unittest.TestCase):
    def test_vertical_line_peak(self):
        e = env("BW = zeros(10); BW(:, 4) = 1;"
                "[H, T, R] = hough(BW);"
                "bin = H(R == 3, T == 0);"
                "[Hh, Th, Rh] = hough(BW,"
                " 'RhoResolution', 0.1);"
                "[mx, idx] = max(Hh(:));"
                "[r, c] = ind2sub(size(Hh), idx);")
        self.assertEqual(arr(e, "H").shape, (27, 180))
        self.assertTrue(np.allclose(arr(e, "T").ravel(),
                                    np.arange(-90, 90)))
        self.assertTrue(np.allclose(arr(e, "R").ravel(),
                                    np.arange(-13, 14)))
        self.assertEqual(float(arr(e, "bin")), 10.0)
        self.assertEqual(float(arr(e, "mx")), 10.0)
        r = int(arr(e, "r")) - 1
        c = int(arr(e, "c")) - 1
        self.assertEqual(float(arr(e, "Th").ravel()[c]), 0.0)
        self.assertEqual(float(arr(e, "Rh").ravel()[r]), 3.0)

    def test_horizontal_and_diagonal(self):
        e = env("BW = zeros(10); BW(5, :) = 1;"
                "[H, T, R] = hough(BW, 'Theta', [-90 0]);"
                "D = eye(10);"
                "[Hd, Td, Rd] = hough(D, 'Theta', -45);")
        H = arr(e, "H")
        R = arr(e, "R").ravel()
        self.assertEqual(H[np.where(R == -4)[0][0], 0], 10.0)
        Hd = arr(e, "Hd")
        Rd = arr(e, "Rd").ravel()
        self.assertEqual(Hd[np.where(Rd == 0)[0][0], 0], 10.0)

    def test_rho_resolution_and_theta_resolution(self):
        e = env("BW = zeros(10); BW(:, 4) = 1;"
                "[H, T, R] = hough(BW, 'RhoResolution', 0.5,"
                " 'Theta', 0);"
                "[H2, T2, R2] = hough(BW,"
                " 'ThetaResolution', 45);")
        self.assertTrue(np.allclose(arr(e, "R").ravel(),
                                    np.arange(-13, 13.5, 0.5)))
        self.assertEqual(arr(e, "H").max(), 10.0)
        self.assertTrue(np.allclose(arr(e, "T2").ravel(),
                                    [-90, -45, 0, 45]))

    def test_empty_image_zero_accumulator(self):
        e = env("[H, T, R] = hough(zeros(4, 6));")
        self.assertEqual(arr(e, "H").max(), 0.0)
        # D = sqrt(3^2 + 5^2) = 5.83, diagonal 6
        self.assertEqual(arr(e, "H").shape, (13, 180))


class TestHoughPeaksLines(unittest.TestCase):
    def test_peaks_default_and_threshold(self):
        e = env("BW = zeros(20); BW(:, 5) = 1; BW(8, :) = 1;"
                "[H, T, R] = hough(BW, 'RhoResolution', 0.1);"
                "P1 = houghpeaks(H);"
                "P2 = houghpeaks(H, 2, 'threshold', 15);"
                "P0 = houghpeaks(H, 5, 'Threshold', 100);")
        self.assertEqual(arr(e, "P1").shape, (1, 2))
        self.assertEqual(arr(e, "P2").shape, (2, 2))
        self.assertEqual(arr(e, "P0").size, 0)
        # strongest lines have 20 votes at theta 0 / -90
        T = arr(e, "T").ravel()
        thetas = sorted(T[arr(e, "P2")[:, 1].astype(int) - 1])
        self.assertEqual(thetas, [-90.0, 0.0])

    def test_peaks_suppression(self):
        e = env("H = zeros(21, 21); H(11, 11) = 10;"
                "H(11, 12) = 9; H(3, 3) = 8;"
                "P = houghpeaks(H, 3, 'Threshold', 1,"
                " 'NHoodSize', [3 3]);")
        P = arr(e, "P")
        self.assertEqual(P.shape, (2, 2))
        self.assertTrue(np.allclose(P[0], [11, 11]))
        self.assertTrue(np.allclose(P[1], [3, 3]))

    def test_lines_endpoints_and_minlength(self):
        e = env("BW = zeros(10); BW(:, 4) = 1;"
                "[H, T, R] = hough(BW,"
                " 'RhoResolution', 0.1);"
                "P = houghpeaks(H);"
                "L0 = houghlines(BW, T, R, P);"
                "L = houghlines(BW, T, R, P,"
                " 'FillGap', 5, 'MinLength', 7);"
                "n0 = length(L0); n = length(L);"
                "p1 = L(1).point1; p2 = L(1).point2;"
                "th = L(1).theta; rh = L(1).rho;")
        self.assertEqual(float(arr(e, "n0")), 0.0)
        self.assertEqual(float(arr(e, "n")), 1.0)
        pts = sorted([arr(e, "p1").ravel().tolist(),
                      arr(e, "p2").ravel().tolist()])
        self.assertEqual(pts, [[4.0, 1.0], [4.0, 10.0]])
        self.assertEqual(float(arr(e, "th")), 0.0)
        self.assertEqual(float(arr(e, "rh")), 3.0)

    def test_lines_fillgap(self):
        e = env("BW = zeros(30, 10);"
                "BW(1:10, 4) = 1; BW(14:30, 4) = 1;"
                "[H, T, R] = hough(BW);"
                "P = houghpeaks(H);"
                "Lm = houghlines(BW, T, R, P,"
                " 'MinLength', 7);"
                "Ls = houghlines(BW, T, R, P,"
                " 'FillGap', 2, 'MinLength', 7);"
                "nm = length(Lm); ns = length(Ls);")
        self.assertEqual(float(arr(e, "nm")), 1.0)
        self.assertEqual(float(arr(e, "ns")), 2.0)


class TestImfindcircles(unittest.TestCase):
    def test_bright_disk(self):
        e = env("[X, Y] = meshgrid(1:41, 1:41);"
                "A = double((X - 21).^2 + (Y - 19).^2 <= 36);"
                "[C, rad, metric] = imfindcircles(A, [5 8]);")
        C = arr(e, "C")
        self.assertEqual(C.shape[1], 2)
        self.assertGreaterEqual(C.shape[0], 1)
        self.assertAlmostEqual(C[0, 0], 21.0, delta=1.0)
        self.assertAlmostEqual(C[0, 1], 19.0, delta=1.0)
        self.assertAlmostEqual(
            float(arr(e, "rad").ravel()[0]), 6.0, delta=1.0)
        self.assertGreater(
            float(arr(e, "metric").ravel()[0]), 0.3)

    def test_dark_disk_and_scalar_radius(self):
        e = env("[X, Y] = meshgrid(1:41, 1:41);"
                "A = 1 - double((X - 15).^2"
                " + (Y - 25).^2 <= 49);"
                "[C, rad] = imfindcircles(A, 7,"
                " 'ObjectPolarity', 'dark');")
        C = arr(e, "C")
        self.assertGreaterEqual(C.shape[0], 1)
        self.assertAlmostEqual(C[0, 0], 15.0, delta=1.0)
        self.assertAlmostEqual(C[0, 1], 25.0, delta=1.0)
        self.assertAlmostEqual(
            float(arr(e, "rad").ravel()[0]), 7.0, delta=1.0)

    def test_blank_image_no_circles(self):
        e = env("[C, rad, metric] ="
                " imfindcircles(zeros(20), [3 6]);")
        self.assertEqual(arr(e, "C").size, 0)
        self.assertEqual(arr(e, "rad").size, 0)


class TestErrors(unittest.TestCase):
    def test_bad_inputs(self):
        for src in (
                "hough(zeros(4, 4, 3));",
                "hough(zeros(4), 'Theta', 90);",
                "hough(zeros(4), 'RhoResolution', 0);",
                "houghpeaks(ones(5), 1, 'NHoodSize', [2 3]);",
                "houghlines(zeros(4), 0, 0, [1 1],"
                " 'FillGap', -1);",
                "imfindcircles(zeros(9), [8 3]);",
                "imfindcircles(zeros(9), 3,"
                " 'Sensitivity', 2);",
                "imfindcircles(zeros(9), 3,"
                " 'ObjectPolarity', 'grey');"):
            with self.assertRaises(EvalError, msg=src):
                env(src)


if __name__ == "__main__":
    unittest.main()
