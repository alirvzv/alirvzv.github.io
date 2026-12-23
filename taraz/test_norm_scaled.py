#!/usr/bin/env python3
"""Guard for Plan-2 step 32: norms and moments are computed with
scaling, so a finite answer is not lost to overflow/underflow.

Differential probing against MathWorks' official norm reference
(vector p-norm sum(abs(v).^p)^(1/p), -Inf giving min(abs(v)),
Frobenius norm defined for N-D arrays as the 2-norm of X(:)) and
exact closed forms found the naive numpy path in the interpreter:
norm([3e307 4e307]) was Inf and norm([3e-200 4e-200]) was 0
where the exact 3-4-5 answer is 5e307 / 5e-200; the Frobenius
norm of diag([3e307 4e307]) was Inf; norm of an N-D array with
'fro' was rejected outright; norm([3 4],0) returned 2 and
norm([3 4],-1) a value where the reference allows only a
positive p, Inf or -Inf. The same unscaled squaring sat under
std/skewness/kurtosis: std([1e200 2e200]) was Inf and
std([1e-200 2e-200]) was 0 where the exact answers are
sqrt(1/2)*1e200 and sqrt(1/2)*1e-200, and the dimensionless
skewness/kurtosis of [0 0 0 1e200] were NaN where homogeneity
requires the [0 0 0 1] values 1.1547005383792515 and 7/3.
var([1e200 2e200]) stays Inf: the true variance 5e399 exceeds
realmax, so overflow there is the correct double answer.
"""
import math
import unittest

from mr import EvalError, run_source


def scalar(src):
    return float(run_source(src).env["r"].ravel()[0])


class TestScaledNorm(unittest.TestCase):
    def test_vector_2norm_extreme_scale(self):
        self.assertEqual(scalar("r = norm([3e307 4e307]);"), 5e307)
        self.assertEqual(scalar("r = norm([3e-200 4e-200]);"), 5e-200)
        self.assertEqual(scalar("r = norm([3 4]);"), 5.0)
        self.assertEqual(scalar("r = norm([3; 4]);"), 5.0)

    def test_vector_pnorm_forms(self):
        self.assertAlmostEqual(scalar("r = norm([3e307 4e307], 1);"),
                               7e307, delta=1e292)
        self.assertEqual(scalar("r = norm([3e307 4e307], Inf);"), 4e307)
        self.assertEqual(scalar("r = norm([3e307 4e307], -Inf);"), 3e307)
        self.assertAlmostEqual(
            scalar("r = norm([1e200 1e200], 3);"),
            2.0 ** (1.0 / 3.0) * 1e200, delta=1e185)
        self.assertAlmostEqual(
            scalar("r = norm([1e-200 1e-200], 3);"),
            2.0 ** (1.0 / 3.0) * 1e-200, delta=1e-215)
        self.assertAlmostEqual(scalar("r = norm([3 4], 0.5);"),
                               (math.sqrt(3.0) + 2.0) ** 2, places=12)

    def test_frobenius_and_nd(self):
        self.assertEqual(
            scalar("r = norm(diag([3e307 4e307]), 'fro');"), 5e307)
        self.assertEqual(
            scalar("r = norm(reshape([3e307 0 0 4e307 0 0 0 0],"
                   "2,2,2), 'fro');"), 5e307)
        self.assertEqual(scalar("r = norm([1 2; 3 4], 'fro');"),
                         math.sqrt(30.0))

    def test_complex_and_special(self):
        self.assertEqual(scalar("r = norm([3e307 + 4e307i]);"), 5e307)
        self.assertEqual(scalar("r = norm([3 + 4i 0]);"), 5.0)
        self.assertEqual(scalar("r = norm([]);"), 0.0)
        self.assertTrue(math.isnan(scalar("r = norm([NaN 1]);")))
        self.assertEqual(scalar("r = norm([Inf 1]);"), math.inf)

    def test_matrix_norms_unchanged(self):
        self.assertEqual(scalar("r = norm(diag([3e307 4e307]));"),
                         4e307)
        self.assertEqual(scalar("r = norm([1 2; 3 4], 1);"), 6.0)
        self.assertEqual(scalar("r = norm([1 2; 3 4], Inf);"), 7.0)

    def test_invalid_p_rejected(self):
        for src in ("r = norm([3 4], 0);", "r = norm([3 4], -1);",
                    "r = norm([1 2; 3 4], 3);",
                    "r = norm([1 2; 3 4], -Inf);"):
            with self.assertRaises(EvalError, msg=src):
                run_source(src)


class TestScaledMoments(unittest.TestCase):
    def test_std_extreme_scale(self):
        self.assertAlmostEqual(scalar("r = std([1e200 2e200]);"),
                               math.sqrt(0.5) * 1e200, delta=1e185)
        self.assertAlmostEqual(scalar("r = std([1e-200 2e-200]);"),
                               math.sqrt(0.5) * 1e-200, delta=1e-215)
        self.assertAlmostEqual(
            scalar("r = std([1e200 2e200 NaN], 0, 'omitnan');"),
            math.sqrt(0.5) * 1e200, delta=1e185)
        self.assertEqual(scalar("r = std([1e308 1e308]);"), 0.0)

    def test_var_overflow_is_true_overflow(self):
        self.assertEqual(scalar("r = var([1e200 2e200]);"), math.inf)
        self.assertEqual(scalar("r = var([1 2 3]);"), 1.0)
        out = run_source("[v, m] = var([1e200 2e200]); r = m;")
        self.assertEqual(float(out.env["r"].ravel()[0]), 1.5e200)

    def test_dimensionless_moments_homogeneous(self):
        self.assertAlmostEqual(scalar("r = skewness([0 0 0 1e200]);"),
                               1.1547005383792515, places=12)
        self.assertAlmostEqual(scalar("r = kurtosis([0 0 0 1e200]);"),
                               7.0 / 3.0, places=12)
        self.assertAlmostEqual(scalar("r = skewness([0 0 0 1e-200]);"),
                               1.1547005383792515, places=12)


if __name__ == "__main__":
    unittest.main()
