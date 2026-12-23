#!/usr/bin/env python3
"""Guard for Plan-2 step 42: k-extremes and tolerance sets.

Differential probing against MathWorks' documented forms found
mink, maxk, topkrows, uniquetol and ismembertol all undefined, so a
real MATLAB script taking the k smallest/largest values, the top
rows of a data set, or matching floating-point values within a
tolerance died at the first call.  Witnesses are MathWorks'
documented examples: uniquetol([1 1.1 1.11 1.12 1.13 2],1e-1) is
[1 2] and with 'highest' is [1.13 2]; the round-off example
x=(1:6)'*pi, A=[x;10.^log10(x)] has 6 uniquetol values where
unique gives 8; topkrows sorts descending by the first column
with later columns breaking ties, and missing values go last.
"""
import math
import unittest

import numpy as np

from mr import CellArray, EvalError, run_source


def val(src, name="x"):
    return run_source(src).env[name]


def env(src):
    return run_source(src).env


class TestMinkMaxk(unittest.TestCase):
    def test_vector_and_indices(self):
        e = env("[x, i] = mink([30 10 20 10], 3);")
        self.assertTrue(np.array_equal(e["x"], [[10, 10, 20]]))
        self.assertTrue(np.array_equal(e["i"], [[2, 4, 3]]))
        e = env("[x, i] = maxk([30 10 20 10], 2);")
        self.assertTrue(np.array_equal(e["x"], [[30, 20]]))
        self.assertTrue(np.array_equal(e["i"], [[1, 3]]))
        # column stays column
        x = val("x = mink([3; 1; 2], 2);")
        self.assertTrue(np.array_equal(x, [[1], [2]]))

    def test_matrix_dim_and_default(self):
        # default: first nonsingleton dimension (columns)
        x = val("x = mink([3 9; 1 4; 2 7], 2);")
        self.assertTrue(np.array_equal(x, [[1, 4], [2, 7]]))
        e = env("[x, i] = maxk([3 9; 1 4], 1, 2);")
        self.assertTrue(np.array_equal(e["x"], [[9], [4]]))
        self.assertTrue(np.array_equal(e["i"], [[2], [2]]))

    def test_nan_omitted_then_filled(self):
        x = val("x = maxk([1 NaN 3], 2);")
        self.assertTrue(np.array_equal(x, [[3, 1]]))
        x = val("x = mink([1 NaN 3], 3);")
        self.assertEqual(x[0, 0], 1)
        self.assertEqual(x[0, 1], 3)
        self.assertTrue(math.isnan(x[0, 2]))

    def test_k_bounds(self):
        x = val("x = maxk([2 1], 5);")  # k > n returns all, sorted
        self.assertTrue(np.array_equal(x, [[2, 1]]))
        x = val("x = mink([2 1], 0);")
        self.assertEqual(x.shape, (1, 0))
        with self.assertRaises(EvalError):
            val("x = mink([2 1], -1);")
        with self.assertRaises(EvalError):
            val("x = mink([2 1], 1.5);")

    def test_complex_and_comparison_method(self):
        # auto compares complex by magnitude, then phase
        x = val("x = mink([3+4i, 1-1i, -2], 2);")
        self.assertTrue(np.array_equal(
            x, np.array([[1 - 1j, -2 + 0j]])))
        x = val("x = maxk([-1 2 -9], 2, 'ComparisonMethod', 'abs');")
        self.assertTrue(np.array_equal(x, [[-9, 2]]))
        x = val("x = mink([2+10i, 3+0i], 1, "
                "'ComparisonMethod', 'real');")
        self.assertTrue(np.array_equal(x, np.array([[2 + 10j]])))

    def test_logical_and_char(self):
        x = val("x = maxk([true false true], 2);")
        self.assertEqual(x.dtype, bool)
        self.assertTrue(np.array_equal(x, [[True, True]]))
        self.assertEqual(val("x = mink('cab', 2);"), "ab")


class TestTopkrows(unittest.TestCase):
    def test_descending_tie_break_and_index(self):
        e = env("A = [10 1; 10 5; 3 9; 10 5];"
                "[x, i] = topkrows(A, 3);")
        self.assertTrue(np.array_equal(
            e["x"], [[10, 5], [10, 5], [10, 1]]))
        self.assertTrue(np.array_equal(e["i"], [[2], [4], [1]]))

    def test_col_and_direction(self):
        # col given: ties keep original order (documented)
        e = env("A = [1 10; 2 10; 3 5]; [x, i] = topkrows(A, 2, 2);")
        self.assertTrue(np.array_equal(e["i"], [[1], [2]]))
        x = val("x = topkrows([1 9; 2 8; 3 7], 2, [1 2], "
                "{'ascend', 'descend'});")
        self.assertTrue(np.array_equal(x, [[1, 9], [2, 8]]))
        x = val("x = topkrows([3; 1; 2], 2, 'ascend');")
        self.assertTrue(np.array_equal(x, [[1], [2]]))

    def test_missing_last_and_k_bounds(self):
        x = val("x = topkrows([1; NaN; 3], 3);")
        self.assertEqual(x[0, 0], 3)
        self.assertEqual(x[1, 0], 1)
        self.assertTrue(math.isnan(x[2, 0]))
        x = val("x = topkrows([2; 1], 10);")  # k > rows: all rows
        self.assertTrue(np.array_equal(x, [[2], [1]]))
        x = val("x = topkrows([2; 1], 0);")
        self.assertEqual(x.shape, (0, 1))

    def test_text_and_table(self):
        x = val("x = topkrows({'banana'; 'apple'; 'cherry'}, 2);")
        self.assertIsInstance(x, CellArray)
        self.assertEqual([r[0] for r in x.data],
                         ["cherry", "banana"])
        e = env("Age = [50; 30; 50]; Score = [1; 9; 7];"
                "T = table(Age, Score);"
                "[x, i] = topkrows(T, 2, 'Score');")
        self.assertTrue(np.array_equal(e["i"], [[2], [3]]))
        self.assertTrue(np.array_equal(
            e["x"].cols[0], [[30], [50]]))

    def test_complex_comparison_method(self):
        x = val("x = topkrows([1+10i; 5+0i], 1, "
                "'ComparisonMethod', 'real');")
        self.assertTrue(np.array_equal(x, np.array([[5 + 0j]])))


class TestUniquetol(unittest.TestCase):
    def test_documented_occurrence_example(self):
        x = val("x = uniquetol([1 1.1 1.11 1.12 1.13 2], 1e-1);")
        self.assertTrue(np.array_equal(x, [[1, 2]]))
        x = val("x = uniquetol([1 1.1 1.11 1.12 1.13 2], 1e-1,"
                " 'highest');")
        self.assertTrue(np.array_equal(x, [[1.13, 2]]))

    def test_documented_roundoff_example(self):
        e = env("x0 = (1:6)'*pi; A = [x0; 10.^log10(x0)];"
                "u = unique(A); c = uniquetol(A);")
        self.assertEqual(e["u"].size, 8)
        self.assertEqual(e["c"].size, 6)
        self.assertTrue(np.allclose(e["c"].ravel(),
                                    e["x0"].ravel()))

    def test_indices(self):
        e = env("[c, ia, ic] = uniquetol([2 1 2.001 1], 0.01,"
                " 'DataScale', 1);")
        self.assertTrue(np.array_equal(e["c"], [[1, 2]]))
        self.assertTrue(np.array_equal(e["ia"], [[2], [1]]))
        self.assertTrue(np.array_equal(
            e["ic"], [[2], [1], [2], [1]]))

    def test_by_rows_and_datascale_inf(self):
        x = val("x = uniquetol([1 100; 1.001 200; 2 300], 0.01,"
                " 'ByRows', true, 'DataScale', [1 Inf]);")
        self.assertTrue(np.array_equal(x, [[1, 100], [2, 300]]))

    def test_output_all_indices(self):
        e = env("[c, ia] = uniquetol([1 1.001 2 1.002], 0.01,"
                " 'DataScale', 1, 'OutputAllIndices', true);")
        self.assertTrue(np.array_equal(e["c"], [[1, 2]]))
        self.assertIsInstance(e["ia"], CellArray)
        self.assertTrue(np.array_equal(
            e["ia"].data[0][0], [[1], [2], [4]]))
        self.assertTrue(np.array_equal(
            e["ia"].data[1][0], [[3]]))

    def test_preserve_range_and_nan_inf(self):
        x = val("x = uniquetol([1 1.05], 0.1, 'DataScale', 1,"
                " 'PreserveRange', true);")
        self.assertTrue(np.array_equal(x, [[1, 1.05]]))
        e = env("[c, ia, ic] = uniquetol([Inf Inf NaN NaN 1],"
                " 0.01, 'DataScale', 1);")
        self.assertEqual(e["c"].size, 4)  # Inf pair, 1, two NaNs
        self.assertEqual(e["ic"].size, 5)

    def test_bad_tol(self):
        with self.assertRaises(EvalError):
            val("x = uniquetol([1 2], 0);")
        with self.assertRaises(EvalError):
            val("x = uniquetol([1 2], -1);")


class TestIsmembertol(unittest.TestCase):
    def test_elementwise_and_locb(self):
        e = env("[lia, loc] = ismembertol([1 2 3], [1.001 3],"
                " 0.01, 'DataScale', 1);")
        self.assertTrue(np.array_equal(
            e["lia"], [[True, False, True]]))
        self.assertTrue(np.array_equal(e["loc"], [[1, 0, 2]]))

    def test_scaled_default_tolerance(self):
        # tol scales with data magnitude: 1e-12 * 1e10 = 0.01
        x = val("x = ismembertol(1e10, 1e10 + 0.005);")
        self.assertTrue(bool(x[0, 0]))
        x = val("x = ismembertol(1, 1.005);")
        self.assertFalse(bool(x[0, 0]))

    def test_by_rows_and_output_all(self):
        e = env("[lia, loc] = ismembertol([1 100; 2 200],"
                " [1.001 0; 1.002 0], 0.01, 'ByRows', true,"
                " 'DataScale', [1 Inf],"
                " 'OutputAllIndices', true);")
        self.assertTrue(np.array_equal(
            e["lia"], [[True], [False]]))
        self.assertTrue(np.array_equal(
            e["loc"].data[0][0], [[1], [2]]))
        self.assertTrue(np.array_equal(
            e["loc"].data[1][0], [[0]]))

    def test_nan_never_member_inf_is(self):
        e = env("[lia, loc] = ismembertol([NaN Inf], [NaN Inf]);")
        self.assertTrue(np.array_equal(
            e["lia"], [[False, True]]))
        self.assertTrue(np.array_equal(e["loc"], [[0, 2]]))


if __name__ == "__main__":
    unittest.main()
