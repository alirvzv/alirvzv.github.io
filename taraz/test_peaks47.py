#!/usr/bin/env python3
"""Guard for Plan-2 step 47: peak finding and local extrema.

Differential probing against MathWorks' documented forms found
findpeaks, islocalmax, islocalmin and islocalextrema all
undefined, so a real MATLAB script picking peaks out of a demand
or vibration signal, or marking local extrema of a series, died
at the first call.  Witnesses are the documented definitions:
a local peak is larger than both neighbours or equal to Inf,
non-Inf endpoints are excluded, a flat peak returns only its
lowest index, MinPeakDistance keeps the tallest peak first and
eliminates peaks within the distance, SortStr 'descend' with
NPeaks returns the largest peaks, width is measured at half
prominence (or half height with WidthReference), and
islocalmax/min mark flat regions at their centre by default
('first'/'last'/'all' with FlatSelection) with prominence
returned by the second output.  All expected numbers below are
hand-computed from those definitions.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def val(src, name="x"):
    return run_source(src).env[name]


def env(src):
    return run_source(src).env


class TestFindpeaks(unittest.TestCase):
    def test_basic_peaks_locs_widths_proms(self):
        e = env("[p, l, w, pr] = findpeaks([1 3 1 2 1]);")
        self.assertTrue(np.array_equal(e["p"], [[3.0, 2.0]]))
        self.assertTrue(np.array_equal(e["l"], [[2.0, 4.0]]))
        self.assertTrue(np.allclose(e["w"], [[1.0, 1.0]]))
        self.assertTrue(np.allclose(e["pr"], [[2.0, 1.0]]))

    def test_flat_peak_lowest_index(self):
        e = env("[p, l, w, pr] = findpeaks([0 2 2 0]);")
        self.assertTrue(np.array_equal(e["p"], [[2.0]]))
        self.assertTrue(np.array_equal(e["l"], [[2.0]]))
        self.assertTrue(np.allclose(e["w"], [[2.0]]))
        self.assertTrue(np.allclose(e["pr"], [[2.0]]))

    def test_endpoints_excluded_inf_included(self):
        e = env("[p, l] = findpeaks([5 1 2 1 5]);")
        self.assertTrue(np.array_equal(e["p"], [[2.0]]))
        self.assertTrue(np.array_equal(e["l"], [[3.0]]))
        e = env("[p, l] = findpeaks([Inf 1 2 1]);")
        self.assertTrue(np.array_equal(e["l"], [[1.0, 3.0]]))
        self.assertTrue(math.isinf(e["p"][0, 0]))
        self.assertEqual(e["p"][0, 1], 2.0)

    def test_column_orientation_and_empty(self):
        e = env("[p, l] = findpeaks([1; 3; 1; 2; 1]);")
        self.assertTrue(np.array_equal(
            e["p"], [[3.0], [2.0]]))
        self.assertTrue(np.array_equal(
            e["l"], [[2.0], [4.0]]))
        e = env("[p, l] = findpeaks([1 2 3]);")
        self.assertEqual(e["p"].shape, (1, 0))
        self.assertEqual(e["l"].shape, (1, 0))

    def test_x_vector_and_sample_rate(self):
        e = env("[p, l, w] = findpeaks([0 3 0 2 0], "
                "[10 20 30 40 50]);")
        self.assertTrue(np.array_equal(e["l"], [[20.0, 40.0]]))
        self.assertTrue(np.allclose(e["w"], [[10.0, 10.0]]))
        e = env("[p, l, w] = findpeaks([0 3 0], 2);")
        self.assertTrue(np.allclose(e["l"], [[0.5]]))
        self.assertTrue(np.allclose(e["w"], [[0.5]]))

    def test_height_threshold_prominence_filters(self):
        y = "[0 5 0 4 0 3 0]"
        e = env(f"[p, l] = findpeaks({y}, 'MinPeakHeight', 4);")
        self.assertTrue(np.array_equal(e["p"], [[5.0, 4.0]]))
        e = env(f"[p, l] = findpeaks({y}, "
                "'MinPeakProminence', 3.5);")
        self.assertTrue(np.array_equal(e["p"], [[5.0, 4.0]]))
        # peak 4 stands 4 above both neighbours, peak 3 stands 3
        e = env("[p, l] = findpeaks([0 4 1 3 1], "
                "'Threshold', 2.5);")
        self.assertTrue(np.array_equal(e["p"], [[4.0]]))

    def test_min_peak_distance_tallest_first(self):
        y = "[0 5 0 4 0 3 0]"
        e = env(f"[p, l] = findpeaks({y}, "
                "'MinPeakDistance', 3);")
        self.assertTrue(np.array_equal(e["p"], [[5.0, 3.0]]))
        self.assertTrue(np.array_equal(e["l"], [[2.0, 6.0]]))
        # separation exactly equal to the distance is kept
        e = env(f"[p, l] = findpeaks({y}, "
                "'MinPeakDistance', 2);")
        self.assertTrue(np.array_equal(
            e["p"], [[5.0, 4.0, 3.0]]))

    def test_sort_and_npeaks(self):
        y = "[0 3 0 5 0 4 0]"
        e = env(f"[p, l] = findpeaks({y}, 'SortStr', "
                "'descend', 'NPeaks', 2);")
        self.assertTrue(np.array_equal(e["p"], [[5.0, 4.0]]))
        self.assertTrue(np.array_equal(e["l"], [[4.0, 6.0]]))
        e = env(f"[p, l] = findpeaks({y}, 'SortStr', "
                "'ascend');")
        self.assertTrue(np.array_equal(
            e["p"], [[3.0, 4.0, 5.0]]))
        e = env(f"[p, l] = findpeaks({y}, 'NPeaks', 2);")
        self.assertTrue(np.array_equal(e["p"], [[3.0, 5.0]]))

    def test_width_filters_and_halfheight(self):
        # narrow spike width 1 at half prominence, plateau
        # peak crossings at 4.5 and 7.5 -> width 3
        y = "[0 4 0 0 4 4 4 0]"
        e = env(f"[p, l, w] = findpeaks({y});")
        self.assertTrue(np.allclose(e["w"], [[1.0, 3.0]]))
        e = env(f"[p, l] = findpeaks({y}, 'MinPeakWidth', 2);")
        self.assertTrue(np.array_equal(e["l"], [[5.0]]))
        e = env(f"[p, l] = findpeaks({y}, 'MaxPeakWidth', 2);")
        self.assertTrue(np.array_equal(e["l"], [[2.0]]))
        # half height of a peak on a pedestal: level 5/2,
        # crossings at 7/6 and 17/6 -> width 5/3, while half
        # prominence (prom 3, level 3.5) gives width 1
        e = env("[p, l, w] = findpeaks([2 5 2], "
                "'WidthReference', 'halfheight');")
        self.assertTrue(np.allclose(e["w"], [[5.0 / 3.0]]))
        e = env("[p, l, w, pr] = findpeaks([2 5 2]);")
        self.assertTrue(np.allclose(e["w"], [[1.0]]))
        self.assertTrue(np.allclose(e["pr"], [[3.0]]))

    def test_prominence_against_higher_peak(self):
        # middle peak 4: left base 0 before higher 6, right
        # base 0 at the end (no higher peak) -> prom 4; peak 2
        # has left base 1 before higher 4 -> prom 1
        e = env("[p, l, w, pr] = findpeaks([0 6 0 4 1 2 0]);")
        self.assertTrue(np.array_equal(
            e["p"], [[6.0, 4.0, 2.0]]))
        self.assertTrue(np.allclose(
            e["pr"], [[6.0, 4.0, 1.0]]))

    def test_errors(self):
        with self.assertRaises(EvalError):
            run_source("x = findpeaks([1 2; 3 4]);")
        with self.assertRaises(EvalError):
            run_source("x = findpeaks([0 1 0], 'Bogus', 1);")
        with self.assertRaises(EvalError):
            run_source("x = findpeaks([0 1 0], [1 2]);")


class TestIslocal(unittest.TestCase):
    def test_max_min_extrema(self):
        x = val("x = islocalmax([1 3 1 2 1]);")
        self.assertTrue(np.array_equal(
            x, [[False, True, False, True, False]]))
        x = val("x = islocalmin([1 3 1 2 1]);")
        self.assertTrue(np.array_equal(
            x, [[False, False, True, False, False]]))
        x = val("x = islocalextrema([1 3 1 2 1]);")
        self.assertTrue(np.array_equal(
            x, [[False, True, True, True, False]]))

    def test_endpoints_never_extrema(self):
        x = val("x = islocalmax([37 37 23 1 1 1]);")
        self.assertFalse(bool(np.any(x)))
        x = val("x = islocalmin([1 1 2]);")
        self.assertFalse(bool(np.any(x)))

    def test_flat_selection(self):
        y = "[0 2 2 2 0]"
        x = val(f"x = islocalmax({y});")
        self.assertTrue(np.array_equal(
            x, [[False, False, True, False, False]]))
        x = val(f"x = islocalmax({y}, 'FlatSelection', "
                "'first');")
        self.assertTrue(np.array_equal(
            x, [[False, True, False, False, False]]))
        x = val(f"x = islocalmax({y}, 'FlatSelection', "
                "'last');")
        self.assertTrue(np.array_equal(
            x, [[False, False, False, True, False]]))
        x = val(f"x = islocalmax({y}, 'FlatSelection', "
                "'all');")
        self.assertTrue(np.array_equal(
            x, [[False, True, True, True, False]]))
        # even-length flat: centre is the lower middle index
        x = val("x = islocalmax([0 2 2 0]);")
        self.assertTrue(np.array_equal(
            x, [[False, True, False, False]]))

    def test_prominence_output_and_filter(self):
        e = env("[tf, p] = islocalmax([1 3 1 2 1]);")
        self.assertTrue(np.allclose(
            e["p"], [[0.0, 2.0, 0.0, 1.0, 0.0]]))
        x = val("x = islocalmax([1 3 1 2 1], "
                "'MinProminence', 1.5);")
        self.assertTrue(np.array_equal(
            x, [[False, True, False, False, False]]))
        e = env("[tf, p] = islocalmin([3 1 3 2 3]);")
        self.assertTrue(np.allclose(
            e["p"], [[0.0, 2.0, 0.0, 1.0, 0.0]]))

    def test_dim_and_matrix_columns(self):
        x = val("x = islocalmax([1 3 1; 2 1 2; 1 3 1]);")
        self.assertTrue(np.array_equal(x, [
            [False, False, False],
            [True, False, True],
            [False, False, False]]))
        x = val("x = islocalmax([1 3 1; 2 1 2], 2);")
        self.assertTrue(np.array_equal(x, [
            [False, True, False],
            [False, False, False]]))

    def test_min_separation_and_max_num(self):
        y = "[0 5 0 4 0 3 0]"
        x = val(f"x = islocalmax({y}, 'MinSeparation', 3);")
        self.assertTrue(np.array_equal(x, [[
            False, True, False, False, False, True, False]]))
        x = val(f"x = islocalmax({y}, 'MaxNumExtrema', 2);")
        self.assertTrue(np.array_equal(x, [[
            False, True, False, True, False, False, False]]))

    def test_sample_points_separation(self):
        x = val("x = islocalmax([0 5 0 4 0], "
                "'SamplePoints', [0 10 20 30 40], "
                "'MinSeparation', 25);")
        self.assertTrue(np.array_equal(
            x, [[False, True, False, False, False]]))

    def test_errors(self):
        with self.assertRaises(EvalError):
            run_source("x = islocalmax([0 1 0], 'Bogus', 1);")
        with self.assertRaises(EvalError):
            run_source("x = islocalmax([0 1 0], "
                       "'FlatSelection', 'middle');")


if __name__ == "__main__":
    unittest.main()
