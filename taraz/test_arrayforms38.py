#!/usr/bin/env python3
"""Guard for Plan-2 step 38: core array forms.

Differential probing against MathWorks' documented syntax found
accumarray, repelem, circshift, blkdiag, kron, issorted,
issortedrows and bounds all undefined, so a real MATLAB script
counting groups with accumarray, expanding elements with repelem,
shifting a signal with circshift, assembling a block system with
blkdiag/kron, or checking sortedness/bounds died at the first
call.  Witnesses are MathWorks' and Octave's worked examples
(the accumarray 101:105 tables, the repelem vector/matrix forms,
the circshift cluster shifts, the issorted complex/NaN example)
plus closed forms for the sz/fun/fillval/issparse, direction,
MissingPlacement and ComparisonMethod rules."""
import unittest

import numpy as np

from mr import CellArray, EvalError, SparseArray, run_source


def val(src, name="x"):
    return run_source(src).env[name]


class TestAccumarray(unittest.TestCase):
    def test_octave_worked_examples(self):
        x = val("x = accumarray([1;2;4;2;4], 101:105);")
        self.assertTrue(np.array_equal(x, [[101], [206], [0], [208]]))
        x = val("x = accumarray([1 1 1; 2 1 2; 2 3 2; 2 1 2; 2 3 2],"
                " 101:105);")
        self.assertEqual(x.shape, (2, 3, 2))
        self.assertTrue(np.array_equal(
            x[:, :, 0], [[101, 0, 0], [0, 0, 0]]))
        self.assertTrue(np.array_equal(
            x[:, :, 1], [[0, 0, 0], [206, 0, 208]]))

    def test_scalar_val_counts_and_row_subs(self):
        # frequency table: scalar val is used for every subscript row
        x = val("x = accumarray([1 3 3 2 3], 1);")
        self.assertTrue(np.array_equal(x, [[1], [1], [3]]))
        x = val("x = accumarray([2; 2; 1], 10);")
        self.assertTrue(np.array_equal(x, [[10], [20]]))

    def test_sz_fun_fillval(self):
        x = val("x = accumarray([1; 3], [10; 30], [4 1]);")
        self.assertTrue(np.array_equal(x, [[10], [0], [30], [0]]))
        # one-column subs with a row sz gives a row result
        x = val("x = accumarray([1; 3], [10; 30], [1 4]);")
        self.assertTrue(np.array_equal(x, [[10, 0, 30, 0]]))
        x = val("x = accumarray([1; 1; 2], [3; 5; 7], [], @mean);")
        self.assertTrue(np.array_equal(x, [[4], [7]]))
        x = val("x = accumarray([1; 3], [10; 30], [3 1], [], -1);")
        self.assertTrue(np.array_equal(x, [[10], [-1], [30]]))
        x = val("x = accumarray([1 2; 2 1], [5 6], [2 3], @sum, 9);")
        self.assertTrue(np.array_equal(x, [[9, 5, 9], [6, 9, 9]]))

    def test_min_max_empty_bins_are_nan(self):
        x = val("x = accumarray([1; 3], [10; 30], [3 1], @min);")
        self.assertEqual(x[0, 0], 10)
        self.assertTrue(np.isnan(x[1, 0]))
        self.assertEqual(x[2, 0], 30)
        # explicit fillval wins over the @min default
        x = val("x = accumarray([1; 3], [10; 30], [3 1], @min, 0);")
        self.assertEqual(x[1, 0], 0)

    def test_cell_subs_and_cell_fun(self):
        x = val("x = accumarray({[1 2 2], [1 1 2]}, [10 20 30]);")
        self.assertTrue(np.array_equal(x, [[10, 0], [20, 30]]))
        x = val("x = accumarray([1; 2; 1], [10; 20; 30], [],"
                " @(v) {v});")
        self.assertIsInstance(x, CellArray)
        self.assertEqual(x.shape, (2, 1))
        self.assertTrue(np.array_equal(x.data[0][0], [[10], [30]]))
        self.assertTrue(np.array_equal(x.data[1][0], [[20]]))

    def test_sparse_output(self):
        x = val("x = accumarray([1 2; 2 1; 1 2], [5 6 7], [], [], 0,"
                " true);")
        self.assertIsInstance(x, SparseArray)
        self.assertTrue(np.array_equal(x.full(), [[0, 12], [6, 0]]))

    def test_errors(self):
        for src in ("x = accumarray([0; 1], [1; 2]);",
                    "x = accumarray([1; 2], [1; 2; 3]);",
                    "x = accumarray([1 2; 3 4], [1; 2], [1 1]);",
                    "x = accumarray([1.5; 2], [1; 2]);"):
            with self.assertRaises(EvalError, msg=src):
                val(src)


class TestRepelem(unittest.TestCase):
    def test_mathworks_vector_forms(self):
        x = val("x = repelem([1 2 3 4], 3);")
        self.assertTrue(np.array_equal(
            x, [[1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]]))
        x = val("x = repelem([1 2 3 4], [2 2 3 3]);")
        self.assertTrue(np.array_equal(
            x, [[1, 1, 2, 2, 3, 3, 3, 4, 4, 4]]))
        # column stays column; a zero count drops the element
        x = val("x = repelem([1; 2; 3], [2; 0; 1]);")
        self.assertTrue(np.array_equal(x, [[1], [1], [3]]))

    def test_mathworks_matrix_forms(self):
        x = val("x = repelem([1 2; 3 4], 3, 2);")
        self.assertTrue(np.array_equal(x, [
            [1, 1, 2, 2], [1, 1, 2, 2], [1, 1, 2, 2],
            [3, 3, 4, 4], [3, 3, 4, 4], [3, 3, 4, 4]]))
        x = val("x = repelem([1 2; 3 4], 1, [2 3]);")
        self.assertTrue(np.array_equal(
            x, [[1, 1, 2, 2, 2], [3, 3, 4, 4, 4]]))
        x = val("x = repelem([1 2; 3 4], [2 1], 1);")
        self.assertTrue(np.array_equal(
            x, [[1, 2], [1, 2], [3, 4]]))

    def test_char_and_cell_and_errors(self):
        self.assertEqual(val("x = repelem('ab', 2);"), "aabb")
        x = val("x = repelem({1, 'a'}, 2);")
        self.assertIsInstance(x, CellArray)
        self.assertEqual(len(x.data[0]), 4)
        self.assertEqual(x.data[0][2], "a")
        self.assertEqual(x.data[0][3], "a")
        with self.assertRaises(EvalError):
            val("x = repelem([1 2 3], [1 2]);")
        with self.assertRaises(EvalError):
            val("x = repelem([1 2], -1);")


class TestCircshift(unittest.TestCase):
    def test_scalar_k_first_nonsingleton(self):
        x = val("x = circshift((1:5)', 3);")
        self.assertTrue(np.array_equal(x, [[3], [4], [5], [1], [2]]))
        x = val("x = circshift([1 2 3 4 5], 2);")
        self.assertTrue(np.array_equal(x, [[4, 5, 1, 2, 3]]))
        x = val("x = circshift([1 2 3 4 5], -1);")
        self.assertTrue(np.array_equal(x, [[2, 3, 4, 5, 1]]))
        # wrap: shifting by the length is the identity
        x = val("x = circshift([1 2 3], 3);")
        self.assertTrue(np.array_equal(x, [[1, 2, 3]]))

    def test_vector_k_and_dim(self):
        a = "[1 1 0; 1 1 0; 0 0 0]"
        x = val(f"x = circshift({a}, [1 1]);")
        self.assertTrue(np.array_equal(
            x, [[0, 0, 0], [0, 1, 1], [0, 1, 1]]))
        x = val(f"x = circshift({a}, 1, 2);")
        self.assertTrue(np.array_equal(
            x, [[0, 1, 1], [0, 1, 1], [0, 0, 0]]))
        x = val("x = circshift([1 2 3; 4 5 6; 7 8 9], [0 1]);")
        self.assertTrue(np.array_equal(
            x, [[3, 1, 2], [6, 4, 5], [9, 7, 8]]))

    def test_char_and_errors(self):
        self.assertEqual(val("x = circshift('abcde', 2);"), "deabc")
        with self.assertRaises(EvalError):
            val("x = circshift([1 2], [1 1 1]);")
        with self.assertRaises(EvalError):
            val("x = circshift([1 2], 1.5);")


class TestBlkdiagKron(unittest.TestCase):
    def test_blkdiag(self):
        x = val("x = blkdiag([1 2; 3 4], [5 6 7], 8);")
        self.assertTrue(np.array_equal(x, [
            [1, 2, 0, 0, 0, 0],
            [3, 4, 0, 0, 0, 0],
            [0, 0, 5, 6, 7, 0],
            [0, 0, 0, 0, 0, 8]]))
        x = val("x = blkdiag(1, 2, 3);")
        self.assertTrue(np.array_equal(
            x, [[1, 0, 0], [0, 2, 0], [0, 0, 3]]))

    def test_blkdiag_sparse_stays_sparse(self):
        x = val("x = blkdiag(sparse([1 0; 0 2]), [3]);")
        self.assertIsInstance(x, SparseArray)
        self.assertTrue(np.array_equal(
            x.full(), [[1, 0, 0], [0, 2, 0], [0, 0, 3]]))

    def test_kron(self):
        x = val("x = kron([1 2; 3 4], [0 5; 6 7]);")
        self.assertTrue(np.array_equal(x, [
            [0, 5, 0, 10],
            [6, 7, 12, 14],
            [0, 15, 0, 20],
            [18, 21, 24, 28]]))
        # identity laws: kron(A, I) and kron(I, A) block structure
        x = val("x = kron([2 3], eye(2));")
        self.assertTrue(np.array_equal(
            x, [[2, 0, 3, 0], [0, 2, 0, 3]]))
        x = val("s = sum(sum(kron(magic(3), ones(3, 2)))); x = s;")
        self.assertEqual(x[0, 0], 45 * 6)

    def test_kron_sparse(self):
        x = val("x = kron(sparse([1 0; 0 1]), [2 3]);")
        self.assertIsInstance(x, SparseArray)
        self.assertTrue(np.array_equal(
            x.full(), [[2, 3, 0, 0], [0, 0, 2, 3]]))


class TestIssortedBounds(unittest.TestCase):
    def test_issorted_directions(self):
        self.assertTrue(val("x = issorted([1 2 2 3]);")[0, 0])
        self.assertFalse(val("x = issorted([1 3 2]);")[0, 0])
        self.assertTrue(val("x = issorted([3 2 2 1], 'descend');")[0, 0])
        self.assertFalse(
            val("x = issorted([1 2 2], 'strictascend');")[0, 0])
        self.assertTrue(val("x = issorted([1 2 3], 'strictascend');")[0, 0])
        self.assertTrue(val("x = issorted([3 2 1], 'monotonic');")[0, 0])
        self.assertFalse(val("x = issorted([3 1 2], 'monotonic');")[0, 0])

    def test_issorted_matrix_and_dim(self):
        # matrix: every column ascending; dim 2: every row
        self.assertTrue(val("x = issorted([1 3; 2 4]);")[0, 0])
        self.assertFalse(val("x = issorted([4 1; 2 3], 2);")[0, 0])
        self.assertTrue(val("x = issorted([1 2; 3 4], 2);")[0, 0])
        self.assertTrue(
            val("x = issorted(magic(5), 2, 'descend') == false;")[0, 0])

    def test_issorted_nan_and_complex_mathworks(self):
        # NaN defaults to the end, as in sort
        self.assertTrue(val("x = issorted([1 2 NaN]);")[0, 0])
        self.assertFalse(val("x = issorted([NaN 1 2]);")[0, 0])
        # MathWorks worked example
        x = val("x = issorted([NaN NaN 1+1i 1+2i 2+2i 3+1i],"
                " 'MissingPlacement', 'first',"
                " 'ComparisonMethod', 'real');")
        self.assertTrue(x[0, 0])
        # magnitude comparison: |3| > |1+2i| breaks ascending abs
        self.assertFalse(val(
            "x = issorted([3 1+2i], 'ComparisonMethod', 'abs');")[0, 0])
        self.assertTrue(val(
            "x = issorted([1+2i 3], 'ComparisonMethod', 'abs');")[0, 0])

    def test_issortedrows(self):
        self.assertTrue(val("x = issortedrows([1 2; 1 3; 2 1]);")[0, 0])
        self.assertFalse(val("x = issortedrows([1 3; 1 2]);")[0, 0])
        # negative column: that column descending
        self.assertTrue(val("x = issortedrows([1 3; 1 2; 2 9], [1 -2]);")[0, 0])
        self.assertFalse(val("x = issortedrows([2 1; 1 9], [1 -2]);")[0, 0])
        self.assertTrue(val("x = issorted([1 2; 2 1], 'rows');")[0, 0])

    def test_bounds(self):
        env = run_source("[lo, hi] = bounds([2 4 -1 10 6 3 0 -16]);").env
        self.assertEqual(env["lo"][0, 0], -16)
        self.assertEqual(env["hi"][0, 0], 10)
        env = run_source("[lo, hi] = bounds([1 5 3; 4 2 6], 2);").env
        self.assertTrue(np.array_equal(env["lo"], [[1], [2]]))
        self.assertTrue(np.array_equal(env["hi"], [[5], [6]]))
        env = run_source("[lo, hi] = bounds([1 5; 4 2], 'all');").env
        self.assertEqual((env["lo"][0, 0], env["hi"][0, 0]), (1, 5))
        # NaN omitted by default, includenan poisons
        env = run_source("[lo, hi] = bounds([1 NaN 3]);").env
        self.assertEqual((env["lo"][0, 0], env["hi"][0, 0]), (1, 3))
        env = run_source("[lo, hi] = bounds([1 NaN 3], 'includenan');").env
        self.assertTrue(np.isnan(env["lo"][0, 0]))


if __name__ == "__main__":
    unittest.main()
