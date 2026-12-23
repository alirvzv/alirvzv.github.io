#!/usr/bin/env python3
"""Guard for Plan-2 step 37: moving-window and cumulative-extreme
forms.  Differential probing against MathWorks' documented syntax
found the whole mov* family (movmean/movsum/movprod/movmedian/
movmin/movmax/movstd/movvar/movmad) and cummin/cummax undefined,
so a real MATLAB script smoothing a demand series with movmean
failed at the first call.  Witnesses are MathWorks' own worked
examples (the movmean/movmin vectors below) plus closed forms for
the endpoint, NaN-flag, weight and direction rules."""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def val(src, name="x"):
    return env(src)[name]


class TestMovmeanDocumented(unittest.TestCase):
    A = "[4 8 6 -1 -2 -3 -1 3 4 5]"

    def test_centered_odd_mathworks_example(self):
        x = val(f"x = movmean({self.A}, 3);")
        self.assertTrue(np.allclose(
            x, [[6, 6, 13 / 3, 1, -2, -2, -1 / 3, 2, 4, 4.5]]))

    def test_even_window_centers_on_current_and_previous(self):
        x = val(f"x = movmean({self.A}, 2);")
        self.assertTrue(np.allclose(
            x, [[4, 6, 7, 2.5, -1.5, -2.5, -2, 1, 3.5, 4.5]]))

    def test_directional_window_trailing(self):
        x = val(f"x = movmean({self.A}, [2 0]);")
        self.assertTrue(np.allclose(
            x, [[4, 6, 6, 13 / 3, 1, -2, -2, -1 / 3, 2, 4]]))

    def test_endpoints_discard_fill_and_numeric(self):
        x = val(f"x = movmean({self.A}, 3, 'Endpoints', 'discard');")
        self.assertTrue(np.allclose(
            x, [[6, 13 / 3, 1, -2, -2, -1 / 3, 2, 4]]))
        x = val(f"x = movmean({self.A}, 3, 'Endpoints', 'fill');")
        self.assertTrue(np.isnan(x[0, 0]) and np.isnan(x[0, -1]))
        self.assertAlmostEqual(x[0, 1], 6.0)
        x = val(f"x = movmean({self.A}, 3, 'Endpoints', 0);")
        self.assertAlmostEqual(x[0, 0], 4.0)    # (0+4+8)/3
        self.assertAlmostEqual(x[0, -1], 3.0)   # (4+5+0)/3

    def test_dim_and_default_columnwise(self):
        x = val("x = movmean([1 2 3; 4 5 6], 3, 2);")
        self.assertTrue(np.allclose(x, [[1.5, 2, 2.5], [4.5, 5, 5.5]]))
        x = val("x = movmean([1 2; 3 4; 5 6], 3);")
        self.assertTrue(np.allclose(x, [[2, 3], [3, 4], [4, 5]]))

    def test_nanflag_default_include_omit_on_request(self):
        x = val("x = movmean([1 NaN 3], 3);")
        self.assertTrue(np.all(np.isnan(x)))
        x = val("x = movmean([1 NaN 3], 3, 'omitnan');")
        self.assertTrue(np.allclose(x, [[1, 2, 3]]))


class TestMovFamily(unittest.TestCase):
    def test_movsum_movprod(self):
        self.assertTrue(np.allclose(
            val("x = movsum([1 2 3 4], 3);"), [[3, 6, 9, 7]]))
        self.assertTrue(np.allclose(
            val("x = movprod([1 2 3 4], 3);"), [[2, 6, 24, 12]]))
        # all-NaN omitted window keeps the identity, as MATLAB does
        x = val("x = movsum([NaN NaN], 2, 'omitnan');")
        self.assertTrue(np.allclose(x, [[0, 0]]))
        x = val("x = movprod([NaN NaN], 2, 'omitnan');")
        self.assertTrue(np.allclose(x, [[1, 1]]))

    def test_movmedian_movmad(self):
        self.assertTrue(np.allclose(
            val("x = movmedian([1 5 2 4], 3);"), [[3, 2, 4, 3]]))
        self.assertTrue(np.allclose(
            val("x = movmad([1 2 3], 3);"), [[0.5, 1, 0.5]]))

    def test_movmin_movmax_nan_default_omit(self):
        a = "[4 8 NaN -1 -2 -3 NaN 3 4 5]"
        self.assertTrue(np.allclose(
            val(f"x = movmin({a}, 3);"),
            [[4, 4, -1, -2, -3, -3, -3, 3, 3, 4]]))
        x = val(f"x = movmin({a}, 3, 'includenan');")
        self.assertTrue(np.allclose(
            x[0, [0, 4, 8, 9]], [4, -3, 3, 4]))
        self.assertTrue(np.all(np.isnan(x[0, [1, 2, 3, 5, 6, 7]])))
        self.assertTrue(np.allclose(
            val("x = movmax([1 5 2 4], 3);"), [[5, 5, 5, 4]]))
        # 'fill' pads movmin with +Inf and movmax with -Inf, so the
        # endpoint extrema survive instead of turning NaN
        self.assertTrue(np.allclose(
            val("x = movmin([3 1 2], 3, 'Endpoints', 'fill');"),
            [[1, 1, 1]]))
        self.assertTrue(np.allclose(
            val("x = movmax([3 1 2], 3, 'Endpoints', 'fill');"),
            [[3, 3, 2]]))

    def test_movstd_movvar_weight(self):
        self.assertTrue(np.allclose(
            val("x = movvar([1 2 3], 3);"), [[0.5, 1, 0.5]]))
        self.assertTrue(np.allclose(
            val("x = movvar([1 2 3], 3, 1);"),
            [[0.25, 2 / 3, 0.25]]))
        self.assertTrue(np.allclose(
            val("x = movstd([1 2 3], 3, 0, 2);"),
            [[np.sqrt(0.5), 1, np.sqrt(0.5)]]))
        # a one-point window has zero spread under either weight
        self.assertTrue(np.allclose(
            val("x = movstd([7 9], 1);"), [[0, 0]]))

    def test_complex_and_scalar(self):
        x = val("x = movmean([1+1i 3+3i], 2);")
        self.assertTrue(np.allclose(x, [[1 + 1j, 2 + 2j]]))
        x = val("x = movmin([3+4i 1-1i], 2);")
        self.assertTrue(np.allclose(x, [[3 + 4j, 1 - 1j]]))
        self.assertTrue(np.allclose(val("x = movmean(5, 3);"), [[5]]))

    def test_bad_window_and_options_error(self):
        for src in ("x = movmean([1 2], 0);",
                    "x = movmean([1 2], 2.5);",
                    "x = movmean([1 2], [1 -1]);",
                    "x = movmean([1 2], 2, 'Endpoints', 'bogus');",
                    "x = movstd([1 2], 2, 2);",
                    "x = movmean([1 2], 2, 'SamplePoints', [0 1]);"):
            with self.assertRaises(EvalError, msg=src):
                run_source(src)


class TestCumminCummax(unittest.TestCase):
    def test_values_and_index(self):
        e = env("[m, i] = cummin([3 1 4 1 5]);")
        self.assertTrue(np.allclose(e["m"], [[3, 1, 1, 1, 1]]))
        self.assertTrue(np.allclose(e["i"], [[1, 2, 2, 2, 2]]))
        e = env("[m, i] = cummax([3 1 4 1 5]);")
        self.assertTrue(np.allclose(e["m"], [[3, 3, 4, 4, 5]]))
        self.assertTrue(np.allclose(e["i"], [[1, 1, 3, 3, 5]]))

    def test_dim_and_reverse(self):
        x = val("x = cummin([0 4 3; 6 5 2], 2);")
        self.assertTrue(np.allclose(x, [[0, 0, 0], [6, 5, 2]]))
        x = val("x = cummin([0 4 3; 6 5 2], 2, 'reverse');")
        self.assertTrue(np.allclose(x, [[0, 3, 3], [2, 2, 2]]))
        e = env("[m, i] = cummax([1 5 2], 'reverse');")
        self.assertTrue(np.allclose(e["m"], [[5, 5, 2]]))
        self.assertTrue(np.allclose(e["i"], [[2, 2, 3]]))

    def test_nan_default_omit_include_on_request(self):
        x = val("x = cummin([NaN 7 13 6]);")
        self.assertTrue(np.isnan(x[0, 0]))
        self.assertTrue(np.allclose(x[0, 1:], [7, 7, 6]))
        x = val("x = cummin([3 NaN 1], 'includenan');")
        self.assertAlmostEqual(x[0, 0], 3.0)
        self.assertTrue(np.all(np.isnan(x[0, 1:])))


if __name__ == "__main__":
    unittest.main()
