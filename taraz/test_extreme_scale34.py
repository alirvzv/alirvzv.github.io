#!/usr/bin/env python3
"""Guard for Plan-2 step 34: linspace/trapz/prod/cumsum keep finite
exact answers at extreme scale.

Differential probing against exact closed forms (and MathWorks'
documented linspace endpoint rule) found intermediate overflow or
underflow losing finite answers: linspace(-1e308, 1e308, 3) was
[NaN Inf 1e308] and linspace(5, 9, 1) was 5 where MATLAB returns
the end point 9; trapz([0 1], [1e308 1e308]) was Inf (exact
1e308); prod([1e200 1e200 1e-200]) was Inf and the reversed order
0 (exact 1e200 / 1e-200); cumsum([1e16 1 1 -1e16]) ended at 0
(exact 2), the same loss step 27 fixed in sum.
"""
import math
import unittest

from mr import run_source


def val(src):
    return run_source(src).env["r"]


def row(src):
    return val(src).ravel().tolist()


class TestLinspaceExtreme(unittest.TestCase):
    def test_opposite_extremes(self):
        self.assertEqual(row("r = linspace(-1e308, 1e308, 3);"),
                         [-1e308, 0.0, 1e308])
        self.assertEqual(row("r = linspace(-1e308, 1e308, 5);"),
                         [-1e308, -5e307, 0.0, 5e307, 1e308])
        self.assertEqual(row("r = linspace(1e308, -1e308, 3);"),
                         [1e308, 0.0, -1e308])
        self.assertEqual(row("r = linspace(-1e308, 1e308, 2);"),
                         [-1e308, 1e308])

    def test_single_point_is_end(self):
        # MathWorks: if n = 1, linspace returns b
        self.assertEqual(row("r = linspace(5, 9, 1);"), [9.0])
        self.assertEqual(row("r = logspace(0, 2, 1);"), [100.0])
        self.assertEqual(row("r = linspace(5, 9, 0);"), [])

    def test_ordinary_unchanged(self):
        self.assertEqual(row("r = linspace(0, 1, 5);"),
                         [0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertEqual(row("r = linspace(0, 0.3, 4);"),
                         [0.0, 0.09999999999999999,
                          0.19999999999999998, 0.3])
        self.assertEqual(row("r = logspace(0, 2, 3);"),
                         [1.0, 10.0, 100.0])


class TestTrapzExtreme(unittest.TestCase):
    def test_finite_area(self):
        self.assertEqual(row("r = trapz([0 1], [1e308 1e308]);"),
                         [1e308])
        self.assertEqual(row("r = trapz([1e308 1e308]);"), [1e308])
        # width 1e-308 times height 1e308 is 1 to rounding
        self.assertAlmostEqual(
            row("r = trapz([0 1e-308], [1e308 1e308]);")[0], 1.0,
            places=14)
        # width 2e308 overflows double; half height keeps it finite
        self.assertEqual(
            row("r = trapz([-1e308 1e308], [0.5 0.5]);"), [1e308])

    def test_cumtrapz_and_ordinary(self):
        self.assertEqual(
            row("r = cumtrapz([0 1 2], [1e308 1e308 1e308]);"),
            [0.0, 1e308, math.inf])
        self.assertEqual(row("r = trapz([0 1 2], [0 1 4]);"), [3.0])
        self.assertEqual(row("r = cumtrapz([0 1 2], [0 1 4]);"),
                         [0.0, 0.5, 3.0])


class TestProdExtreme(unittest.TestCase):
    def test_order_independent_scale(self):
        self.assertEqual(row("r = prod([1e200 1e200 1e-200]);"),
                         [1e200])
        self.assertEqual(row("r = prod([1e-200 1e-200 1e200]);"),
                         [1e-200])
        self.assertEqual(
            row("r = cumprod([1e200 1e200 1e-200]);"),
            [1e200, math.inf, 1e200])

    def test_zero_and_nonfinite_kept(self):
        self.assertEqual(row("r = prod([0 1e200 1e200]);"), [0.0])
        self.assertTrue(math.isnan(row("r = prod([0 Inf]);")[0]))
        self.assertEqual(row("r = prod([2 NaN], 'omitnan');"), [2.0])
        self.assertEqual(row("r = prod([2 3 4]);"), [24.0])
        self.assertEqual(row("r = prod([1 2; 3 4], 2);"), [2.0, 12.0])
        self.assertEqual(row("r = cumprod([2 3 4]);"),
                         [2.0, 6.0, 24.0])


class TestCumsumAccuracy(unittest.TestCase):
    def test_small_terms_survive(self):
        self.assertEqual(row("r = cumsum([1e16 1 1 -1e16]);"),
                         [1e16, 1e16, 1e16 + 2, 2.0])
        self.assertEqual(
            row("r = cumsum([1e16 1 1 -1e16], 'omitnan');")[-1], 2.0)
        self.assertEqual(row("r = cumsum([1 2 3]);"), [1.0, 3.0, 6.0])
        self.assertEqual(row("r = cumsum([1 2; 3 4], 2);"),
                         [1.0, 3.0, 3.0, 7.0])


if __name__ == "__main__":
    unittest.main()
