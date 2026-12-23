#!/usr/bin/env python3
"""Guard for Plan-2 step 33: quantile interpolation and Pearson
correlation keep finite exact answers at extreme scale.

Differential probing against exact closed forms found the naive
forms losing the answer to intermediate overflow/underflow:
median([-1e308 1e308]) was Inf (exact 0) because the quantile
interpolation formed xs[hi] - xs[lo] = Inf, and the same Inf sat
in prctile/quantile/iqr at every interior probability;
corrcoef([1e200 2e200 3e200], [2e200 4e200 6e200]) was NaN off
the diagonal (exact 1) because squared deviations overflow, at
1e-200 scale they underflow to zero and even the diagonal read
NaN through var(v) > 0.  Correlation is dimensionless and the
quantile is a convex combination, so both scale.
"""
import math
import unittest

from mr import run_source


def val(src):
    return run_source(src).env["r"]


def scalar(src):
    return float(val(src).ravel()[0])


class TestQuantileExtreme(unittest.TestCase):
    def test_median_opposite_extremes(self):
        self.assertEqual(scalar("r = median([-1e308 1e308]);"), 0.0)
        self.assertEqual(
            scalar("r = median([-1.5e308 1e308]);"), -2.5e307)
        self.assertEqual(
            scalar("r = median([-1e308 1e308], 'omitnan');"), 0.0)

    def test_prctile_quantile_iqr_extremes(self):
        self.assertEqual(
            val("r = prctile([-1e308 1e308], [25 50 75]);")
            .ravel().tolist(), [-5e307, 0.0, 5e307])
        self.assertEqual(
            scalar("r = quantile([-1e308 1e308], 0.25);"), -5e307)
        self.assertEqual(scalar("r = iqr([-1e308 1e308]);"), 1e308)

    def test_knots_and_infinities(self):
        # frac == 0 is the knot itself, even beside Inf
        self.assertEqual(
            scalar("r = prctile([1 Inf], 0);"), 1.0)
        self.assertEqual(
            scalar("r = median([Inf Inf]);"), math.inf)
        self.assertTrue(
            math.isnan(scalar("r = median([-Inf Inf]);")))

    def test_ordinary_values_unchanged(self):
        self.assertEqual(scalar("r = median([1 3 2 4]);"), 2.5)
        self.assertEqual(
            scalar("r = prctile([1 2 3 4], 25);"), 1.75)
        # close large values keep the accurate difference form
        self.assertEqual(
            scalar("r = median([1e16 1e16+2]);"), 1e16 + 1)


class TestCorrExtreme(unittest.TestCase):
    def test_corrcoef_large_scale(self):
        r = val("r = corrcoef([1e200 2e200 3e200],"
                " [2e200 4e200 6e200]);")
        self.assertEqual(r.tolist(), [[1.0, 1.0], [1.0, 1.0]])

    def test_corrcoef_small_scale(self):
        r = val("r = corrcoef([1e-200 2e-200 3e-200],"
                " [2e-200 4e-200 6e-200]);")
        self.assertEqual(r.tolist(), [[1.0, 1.0], [1.0, 1.0]])

    def test_corr_exact_value_at_scale(self):
        # exact 3/sqrt(84) for [1 2 4] vs [1 3 2], any scale
        exact = 3.0 / math.sqrt(84.0)
        for s in ("1", "1e200", "1e-200"):
            r = val(f"r = corrcoef([{s} 2*{s} 4*{s}],"
                    f" [{s} 3*{s} 2*{s}]);")
            self.assertAlmostEqual(r[0, 1], exact, places=14)

    def test_corr_negative_and_mixed_scale(self):
        self.assertEqual(
            scalar("r = corr([1e200;2e200;3e200],"
                   " [3e-200;2e-200;1e-200]);"), -1.0)

    def test_constant_and_nonfinite_stay_nan(self):
        r = val("r = corrcoef([1e200 1e200 1e200], [1 2 3]);")
        self.assertTrue(math.isnan(r[0, 0]))
        self.assertTrue(math.isnan(r[0, 1]))
        r = val("r = corrcoef([1 Inf 3], [1 2 3]);")
        self.assertTrue(math.isnan(r[0, 0]))
        self.assertTrue(math.isnan(r[0, 1]))


if __name__ == "__main__":
    unittest.main()
