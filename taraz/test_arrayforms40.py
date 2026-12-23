#!/usr/bin/env python3
"""Guard for Plan-2 step 40: indexing / apply-to-array forms.

Differential probing against MathWorks' documented array-manipulation
and function-handle lists found sub2ind, ind2sub, shiftdim, flipdim,
bsxfun, arrayfun, mat2cell, pagefun and colon all undefined, and --
the reason the canonical bsxfun(@plus, ...) / pagefun(@mtimes, ...)
examples could never run -- the operator functions themselves
(plus, minus, times, rdivide, ldivide, mtimes, mpower, power,
eq/ne/lt/le/gt/ge, uminus, uplus, transpose, ctranspose) undefined
as callable functions, so a real MATLAB script converting subscripts,
expanding singletons, applying a function element-wise or page-wise,
or partitioning a matrix into cells died at the first call.
Witnesses are MathWorks' documented examples and closed forms:
sub2ind([3 3],[2 3],[1 2]) = [2 6], ind2sub([3 3],[1 5 9]) gives
rows [1 2 3] and columns [1 2 3], bsxfun singleton expansion, and
page-wise matrix multiplication.
"""
import unittest

import numpy as np

from mr import CellArray, EvalError, StringArray, run_source


def val(src, name="x"):
    return run_source(src).env[name]


class TestSub2Ind(unittest.TestCase):
    def test_documented_example(self):
        x = val("x = sub2ind([3 3], [2 3], [1 2]);")
        self.assertTrue(np.array_equal(x, [[2, 6]]))
        env = run_source("[r, c] = ind2sub([3 3], [1 5 9]);").env
        self.assertTrue(np.array_equal(env["r"], [[1, 2, 3]]))
        self.assertTrue(np.array_equal(env["c"], [[1, 2, 3]]))

    def test_roundtrip_nd(self):
        self.assertEqual(
            val("x = sub2ind([2 3 4], 2, 3, 4);")[0, 0], 24)
        env = run_source("[i, j, k] = ind2sub([2 3 4], 24);").env
        self.assertEqual(
            [env[n][0, 0] for n in ("i", "j", "k")], [2, 3, 4])
        # fewer outputs than dimensions: the last subscript
        # combines the remaining dimensions, as documented
        env = run_source("[r, c] = ind2sub([2 3 4], 24);").env
        self.assertEqual([env["r"][0, 0], env["c"][0, 0]], [2, 12])
        # round trip over every element of a 2x3x4 array
        x = val("A = reshape(1:24, 2, 3, 4);"
                "[i, j, k] = ind2sub(size(A), 1:24);"
                "x = sub2ind(size(A), i, j, k);")
        self.assertTrue(np.array_equal(x, [np.arange(1, 25)]))

    def test_scalar_broadcast_and_errors(self):
        x = val("x = sub2ind([3 3], 2, [1 2 3]);")
        self.assertTrue(np.array_equal(x, [[2, 5, 8]]))
        for src in ("x = sub2ind([3 3], 4, 1);",
                    "x = sub2ind([3 3], 0, 1);",
                    "x = sub2ind([3 3], 1.5, 1);",
                    "x = ind2sub([3 3], 10);",
                    "x = ind2sub([3 3], 0);"):
            with self.assertRaises(EvalError, msg=src):
                val(src)


class TestShiftFlipDim(unittest.TestCase):
    def test_shiftdim_positive_and_negative(self):
        env = run_source(
            "A = reshape(1:24, 2, 3, 4); B = shiftdim(A, 1);"
            "s = size(B); v = B(1, 1, 2);").env
        self.assertTrue(np.array_equal(env["s"], [[3, 4, 2]]))
        self.assertEqual(env["v"][0, 0], 2)  # A(2,1,1)
        x = val("x = size(shiftdim([1 2; 3 4], -1));")
        self.assertTrue(np.array_equal(x, [[1, 2, 2]]))
        x = val("x = shiftdim([1 2 3], 1);")
        self.assertTrue(np.array_equal(x, [[1], [2], [3]]))
        x = val("x = shiftdim([1 2; 3 4], 2);")
        self.assertTrue(np.array_equal(x, [[1, 2], [3, 4]]))

    def test_shiftdim_leading_singletons(self):
        env = run_source("[B, n] = shiftdim(zeros(1, 1, 3));"
                         "s = size(B);").env
        self.assertTrue(np.array_equal(env["s"], [[3, 1]]))
        self.assertEqual(env["n"][0, 0], 2)
        env = run_source("[B, n] = shiftdim([1 2 3]);").env
        self.assertTrue(np.array_equal(env["B"], [[1], [2], [3]]))
        self.assertEqual(env["n"][0, 0], 1)
        env = run_source("[B, n] = shiftdim([1; 2; 3]);").env
        self.assertEqual(env["n"][0, 0], 0)

    def test_flipdim(self):
        x = val("x = flipdim([1 2; 3 4], 1);")
        self.assertTrue(np.array_equal(x, [[3, 4], [1, 2]]))
        x = val("x = flipdim([1 2; 3 4], 2);")
        self.assertTrue(np.array_equal(x, [[2, 1], [4, 3]]))
        # dimension past the end flips nothing, as flip does
        x = val("x = flipdim([1 2; 3 4], 3);")
        self.assertTrue(np.array_equal(x, [[1, 2], [3, 4]]))
        # logical type and cell contents survive
        x = val("x = flipdim([true false], 2);")
        self.assertEqual(x.dtype, bool)
        self.assertTrue(np.array_equal(x, [[False, True]]))
        x = val("x = flipdim({1, 2; 3, 4}, 1);")
        self.assertIsInstance(x, CellArray)
        self.assertEqual(x.data[0][0][0, 0], 3)
        with self.assertRaises(EvalError):
            val("x = flipdim([1 2], 0);")


class TestOperatorFunctions(unittest.TestCase):
    def test_binary_operators_as_functions(self):
        cases = {
            "x = plus(1, 2);": 3,
            "x = minus(1, 2);": -1,
            "x = times(3, 4);": 12,
            "x = rdivide(1, 4);": 0.25,
            "x = ldivide(4, 1);": 0.25,
            "x = power(2, 10);": 1024,
            "x = uminus(5);": -5,
            "x = uplus(5);": 5,
        }
        for src, want in cases.items():
            self.assertEqual(val(src)[0, 0], want, src)
        x = val("x = mtimes([1 2; 3 4], [5 6; 7 8]);")
        self.assertTrue(np.array_equal(x, [[19, 22], [43, 50]]))
        x = val("x = mpower([1 1; 0 1], 3);")
        self.assertTrue(np.array_equal(x, [[1, 3], [0, 1]]))
        # singleton expansion is the operator's, unchanged
        x = val("x = plus([1; 2], [10 20]);")
        self.assertTrue(np.array_equal(x, [[11, 21], [12, 22]]))

    def test_comparisons_are_logical(self):
        for src, want in (("x = eq(2, 2);", True),
                          ("x = ne(2, 2);", False),
                          ("x = lt(2, 3);", True),
                          ("x = le(3, 3);", True),
                          ("x = gt(2, 3);", False),
                          ("x = ge(3, 3);", True)):
            x = val(src)
            self.assertEqual(x.dtype, bool, src)
            self.assertEqual(bool(x[0, 0]), want, src)

    def test_transpose_forms(self):
        x = val("x = transpose([1 2; 3 4]);")
        self.assertTrue(np.array_equal(x, [[1, 3], [2, 4]]))
        # .' does not conjugate, ' does
        x = val("x = transpose([1+2i, 3]);")
        self.assertEqual(x[0, 0], 1 + 2j)
        x = val("x = ctranspose([1+2i, 3]);")
        self.assertEqual(x[0, 0], 1 - 2j)

    def test_colon_function(self):
        x = val("x = colon(1, 5);")
        self.assertTrue(np.array_equal(x, [[1, 2, 3, 4, 5]]))
        x = val("x = colon(1, 2, 9);")
        self.assertTrue(np.array_equal(x, [[1, 3, 5, 7, 9]]))
        self.assertEqual(val("x = colon(5, 1);").shape, (1, 0))


class TestBsxfun(unittest.TestCase):
    def test_singleton_expansion(self):
        x = val("x = bsxfun(@plus, [1; 2; 3], [10 20]);")
        self.assertTrue(np.array_equal(
            x, [[11, 21], [12, 22], [13, 23]]))
        x = val("x = bsxfun(@times, [1 2 3], [10; 20]);")
        self.assertTrue(np.array_equal(
            x, [[10, 20, 30], [20, 40, 60]]))
        x = val("x = bsxfun(@eq, [1 2 3], 2);")
        self.assertEqual(x.dtype, bool)
        self.assertTrue(np.array_equal(x, [[False, True, False]]))
        x = val("x = bsxfun(@(a, b) a^2 + b, [1 2], 10);")
        self.assertTrue(np.array_equal(x, [[11, 14]]))

    def test_nd_and_empty_and_errors(self):
        env = run_source(
            "A = reshape(1:8, 2, 2, 2);"
            "B = bsxfun(@plus, A, reshape([100 200], 1, 1, 2));"
            "s = size(B); v = B(1, 1, 2);").env
        self.assertTrue(np.array_equal(env["s"], [[2, 2, 2]]))
        self.assertEqual(env["v"][0, 0], 205)  # A(1,1,2)=5
        self.assertEqual(
            val("x = bsxfun(@plus, zeros(0, 3), ones(1, 3));").shape,
            (0, 3))
        with self.assertRaises(EvalError):
            val("x = bsxfun(@plus, [1 2], [1 2 3]);")
        with self.assertRaises(EvalError):
            # bsxfun's function must return a scalar
            val("x = bsxfun(@(a, b) [a b], 1, 2);")


class TestArrayfun(unittest.TestCase):
    def test_elementwise(self):
        x = val("x = arrayfun(@(v) v^2, [1 2 3]);")
        self.assertTrue(np.array_equal(x, [[1, 4, 9]]))
        x = val("x = arrayfun(@plus, [1 2], [10 20]);")
        self.assertTrue(np.array_equal(x, [[11, 22]]))
        x = val("x = arrayfun(@(v) v > 1, [1 2 3]);")
        self.assertEqual(x.dtype, bool)
        self.assertTrue(np.array_equal(x, [[False, True, True]]))
        # ND shape is preserved
        env = run_source(
            "B = arrayfun(@(v) v + 1, reshape(1:8, 2, 2, 2));"
            "s = size(B); v = B(2, 2, 2);").env
        self.assertTrue(np.array_equal(env["s"], [[2, 2, 2]]))
        self.assertEqual(env["v"][0, 0], 9)

    def test_uniform_output_false_and_error_handler(self):
        x = val("x = arrayfun(@(v) [v v], [1 2],"
                " 'UniformOutput', false);")
        self.assertIsInstance(x, CellArray)
        self.assertTrue(np.array_equal(x.data[0][1], [[2, 2]]))
        with self.assertRaises(EvalError):
            val("x = arrayfun(@(v) [v v], [1 2]);")
        x = val("x = arrayfun(@(v) 1/(v-2), [1 2 3],"
                " 'ErrorHandler', @(S, v) -1);")
        # 1/0 is Inf in MATLAB arithmetic, not an error: no handler
        self.assertTrue(np.isinf(x[0, 1]))
        x = val("x = arrayfun(@sqrt, [4 -1],"
                " 'ErrorHandler', @(S, v) 0);")
        self.assertEqual(x[0, 0], 2)
        # sqrt(-1) promotes to complex, still not an error
        self.assertEqual(complex(x[0, 1]), 1j)

    def test_error_handler_catches(self):
        x = val("x = arrayfun(@(v) error('boom'), [1 2],"
                " 'ErrorHandler', @(S, v) 7);")
        self.assertTrue(np.array_equal(x, [[7, 7]]))

    def test_multiple_outputs_and_types(self):
        env = run_source("[g, c] = arrayfun(@gcd, [6 10], [4 15]);"
                         ).env
        self.assertTrue(np.array_equal(env["g"], [[2, 5]]))
        # Bezout: 6*c1 + 4*d1 = 2 for the first element
        self.assertEqual(6 * env["c"][0, 0] % 2, 0)
        x = val("x = arrayfun(@upper, 'ab');")
        self.assertEqual(x, "AB")
        x = val('x = arrayfun(@(s) strlength(s), ["a", "bb"]);')
        self.assertTrue(np.array_equal(x, [[1, 2]]))
        self.assertEqual(val("x = arrayfun(@(v) v, []);").shape,
                         (0, 0))
        with self.assertRaises(EvalError):
            val("x = arrayfun(@plus, [1 2], [1 2 3]);")


class TestMat2Cell(unittest.TestCase):
    def test_partition_and_roundtrip(self):
        env = run_source(
            "A = [1 2 3; 4 5 6]; C = mat2cell(A, [1 1], [2 1]);"
            "s = size(C); a = C{1, 1}; b = C{2, 2};"
            "R = cell2mat(C);").env
        self.assertTrue(np.array_equal(env["s"], [[2, 2]]))
        self.assertTrue(np.array_equal(env["a"], [[1, 2]]))
        self.assertEqual(env["b"][0, 0], 6)
        self.assertTrue(np.array_equal(
            env["R"], [[1, 2, 3], [4, 5, 6]]))

    def test_zero_dist_char_and_errors(self):
        env = run_source(
            "C = mat2cell([1 2; 3 4], [2 0], [2]); s = size(C);"
            "e = size(C{2, 1});").env
        self.assertTrue(np.array_equal(env["s"], [[2, 1]]))
        self.assertTrue(np.array_equal(env["e"], [[0, 2]]))
        x = val("x = mat2cell('abcd', [1], [2 2]);")
        self.assertIsInstance(x, CellArray)
        self.assertEqual(x.data[0], ["ab", "cd"])
        with self.assertRaises(EvalError):
            val("x = mat2cell([1 2; 3 4], [1], [2]);")
        with self.assertRaises(EvalError):
            val("x = mat2cell([1 2; 3 4], [3], [2]);")


class TestPagefun(unittest.TestCase):
    def test_pagewise_mtimes_and_det(self):
        env = run_source(
            "A = cat(3, [1 2; 3 4], [5 6; 7 8]);"
            "B = pagefun(@mtimes, A, A); s = size(B);"
            "p1 = B(:, :, 1); p2 = B(:, :, 2);"
            "d = pagefun(@det, A); sd = size(d);").env
        self.assertTrue(np.array_equal(env["s"], [[2, 2, 2]]))
        self.assertTrue(np.array_equal(env["p1"], [[7, 10], [15, 22]]))
        self.assertTrue(np.array_equal(
            env["p2"], [[67, 78], [91, 106]]))
        self.assertTrue(np.array_equal(env["sd"], [[1, 1, 2]]))
        self.assertTrue(np.allclose(env["d"].ravel(), [-2, -2]))

    def test_page_shape_change_and_broadcast(self):
        env = run_source(
            "A = cat(3, [1 2; 3 4], [5 6; 7 8]);"
            "B = pagefun(@(p) sum(p, 1), A); s = size(B);"
            "C = pagefun(@plus, A, [100 200; 300 400]);"
            "v = C(1, 1, 2);").env
        self.assertTrue(np.array_equal(env["s"], [[1, 2, 2]]))
        self.assertEqual(env["v"][0, 0], 105)
        # a plain matrix is a single page
        x = val("x = pagefun(@mtimes, [1 2; 3 4], [1 0; 0 1]);")
        self.assertTrue(np.array_equal(x, [[1, 2], [3, 4]]))


if __name__ == "__main__":
    unittest.main()
