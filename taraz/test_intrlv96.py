#!/usr/bin/env python3
"""Guard for Plan-2 step 96: interleaving.

intrlv, deintrlv, matintrlv, matdeintrlv, randintrlv,
randdeintrlv, convintrlv, convdeintrlv, helintrlv and
heldeintrlv were all undefined, so the documented MathWorks
interleaving workflows died at the first call.

Witnesses are the documented MathWorks examples.
deintrlv page: data 10:10:100 with elements
[6 3 7 8 5 1 2 4 9 10] interleaves to
[60 30 70 80 50 10 20 40 90 100] (out = data(elements)),
and the matrix form permutes each column.  matintrlv page:
matintrlv([1..6; 2 4..12]',2,3) and (...,3,2) matrices.
helintrlv page: col=3, ngrp=4, stp=1, [1:12]' interleaves
to [1 0 0 2 5 0 3 6 9 4 7 10]' with state.value
{[], 8, [11 12]}, and the second block [13:24]' with that
state gives [13 8 11 14 17 12 15 18 21 16 19 22]'.
heldeintrlv page: col=4, ngrp=3, stp=2 pair delay
col*ngrp*ceil(stp*(col-1)/ngrp) = 24 and symbol error
rate 0 after truncating the delay.  convintrlv/
convdeintrlv: delays (k-1)*slope against (N-k)*slope,
pair delay N*(N-1)*slope; the nrows=3, slope=1 stream
1:10 interleaves to [1 0 0 4 2 0 7 5 3 10] and
deinterleaving it gives six zeros then 1 2 3 4.
randintrlv legacy integer state (documented st2=4831
form): same state repeats and randdeintrlv inverts it.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestIntrvl(unittest.TestCase):
    def test_documented_vector_and_inverse(self):
        e = env("data = 10:10:100; "
                "elements = [6 3 7 8 5 1 2 4 9 10]; "
                "a = intrlv(data, elements); "
                "b = deintrlv(a, elements)")
        np.testing.assert_array_equal(
            arr(e, "a"),
            [[60, 30, 70, 80, 50, 10, 20, 40, 90, 100]])
        np.testing.assert_array_equal(arr(e, "b"), arr(e, "data"))

    def test_documented_matrix_columns_and_column_vector(self):
        e = env("data = [(10:10:100)' (0.1:0.1:1)']; "
                "elements = [6 3 7 8 5 1 2 4 9 10]; "
                "a = intrlv(data, elements); "
                "b = deintrlv(a, elements); "
                "c = intrlv([1;2;3], [3 1 2])")
        np.testing.assert_array_equal(arr(e, "a")[:, 0],
                                      [60, 30, 70, 80, 50,
                                       10, 20, 40, 90, 100])
        np.testing.assert_allclose(arr(e, "b"), arr(e, "data"))
        np.testing.assert_array_equal(arr(e, "c"), [[3], [1], [2]])

    def test_bad_permutation_errors(self):
        for src in ("a = intrlv([1 2 3], [1 1 2])",
                    "a = intrlv([1 2 3], [1 2])",
                    "a = deintrlv([1 2 3], [0 1 2])",
                    "a = intrlv([1 2; 3 4], [1 2 3])"):
            with self.assertRaises(EvalError):
                env(src)


class TestMatIntrvl(unittest.TestCase):
    def test_documented_matrices(self):
        e = env("d = [1 2 3 4 5 6; 2 4 6 8 10 12]'; "
                "b = matintrlv(d, 2, 3); "
                "c = matintrlv(d, 3, 2); "
                "r = matdeintrlv(b, 2, 3)")
        np.testing.assert_array_equal(arr(e, "b"),
                                      [[1, 2], [4, 8], [2, 4],
                                       [5, 10], [3, 6], [6, 12]])
        np.testing.assert_array_equal(arr(e, "c"),
                                      [[1, 2], [3, 6], [5, 10],
                                       [2, 4], [4, 8], [6, 12]])
        np.testing.assert_array_equal(arr(e, "r"), arr(e, "d"))

    def test_row_vector_keeps_shape_and_inverse(self):
        e = env("a = matintrlv(1:6, 2, 3); "
                "b = matdeintrlv(a, 2, 3); "
                "c = matintrlv((1:6)', 3, 2)")
        np.testing.assert_array_equal(arr(e, "a"),
                                      [[1, 4, 2, 5, 3, 6]])
        np.testing.assert_array_equal(arr(e, "b"), [[1, 2, 3, 4, 5, 6]])
        np.testing.assert_array_equal(
            arr(e, "c"), [[1], [3], [5], [2], [4], [6]])

    def test_size_mismatch_errors(self):
        for src in ("a = matintrlv(1:5, 2, 3)",
                    "a = matdeintrlv([1 2; 3 4], 2, 3)",
                    "a = matintrlv(1:6, 0, 3)"):
            with self.assertRaises(EvalError):
                env(src)


class TestRandIntrvl(unittest.TestCase):
    def test_legacy_state_repeatable_and_inverse(self):
        e = env("data = 1:20; "
                "a = randintrlv(data, 4831); "
                "b = randintrlv(data, 4831); "
                "c = randdeintrlv(a, 4831); "
                "d = randintrlv(data, 4832)")
        np.testing.assert_array_equal(arr(e, "a"), arr(e, "b"))
        np.testing.assert_array_equal(arr(e, "c"), arr(e, "data"))
        np.testing.assert_array_equal(np.sort(arr(e, "a")),
                                      arr(e, "data"))
        self.assertFalse(np.array_equal(arr(e, "a"), arr(e, "d")))

    def test_matrix_columns_same_permutation(self):
        e = env("data = [(1:10)' (101:110)']; "
                "a = randintrlv(data, 7); "
                "b = randdeintrlv(a, 7)")
        np.testing.assert_array_equal(arr(e, "a")[:, 1] - 100,
                                      arr(e, "a")[:, 0])
        np.testing.assert_array_equal(arr(e, "b"), arr(e, "data"))


class TestConvIntrvl(unittest.TestCase):
    def test_documented_stream_and_delay(self):
        e = env("x = 1:10; "
                "y = convintrlv(x, 3, 1); "
                "z = convdeintrlv(y, 3, 1)")
        np.testing.assert_array_equal(
            arr(e, "y"), [[1, 0, 0, 4, 2, 0, 7, 5, 3, 10]])
        np.testing.assert_array_equal(
            arr(e, "z"), [[0, 0, 0, 0, 0, 0, 1, 2, 3, 4]])

    def test_padded_pair_recovers_with_delay(self):
        e = env("x = (1:20)'; nrows = 3; slope = 2; "
                "D = nrows*(nrows-1)*slope; "
                "a = convintrlv([x; zeros(D,1)], nrows, slope); "
                "b = convdeintrlv(a, nrows, slope); "
                "r = b(D+1:end)'")
        np.testing.assert_array_equal(arr(e, "r"), arr(e, "x"))

    def test_state_continuation_matches_one_shot(self):
        e = env("x = (1:16)'; "
                "[y1, st] = convintrlv(x(1:7)', 3, 2); "
                "y2 = convintrlv(x(8:16)', 3, 2, st); "
                "y = convintrlv(x, 3, 2); "
                "idx = st.index")
        np.testing.assert_array_equal(
            np.vstack([arr(e, "y1"), arr(e, "y2")]), arr(e, "y"))
        self.assertEqual(arr(e, "idx").item(), 2)

    def test_deintrlv_state_continuation(self):
        e = env("x = (1:16)'; "
                "y = convintrlv(x, 4, 1); "
                "[z1, st] = convdeintrlv(y(1:5)', 4, 1); "
                "z2 = convdeintrlv(y(6:16)', 4, 1, st); "
                "z = convdeintrlv(y, 4, 1)")
        np.testing.assert_array_equal(
            np.vstack([arr(e, "z1"), arr(e, "z2")]), arr(e, "z"))

    def test_matrix_columns_and_errors(self):
        e = env("x = [(1:6)' (101:106)']; "
                "y = convintrlv(x, 3, 1)")
        # second column is first + 100 wherever a symbol emerges,
        # and 0 in the register-fill positions
        first = arr(e, "y")[:, 0]
        second = arr(e, "y")[:, 1]
        np.testing.assert_array_equal(
            second[first != 0], first[first != 0] + 100)
        np.testing.assert_array_equal(second[first == 0], [0, 0, 0])
        for src in ("y = convintrlv(1:6, 0, 1)",
                    "y = convdeintrlv(1:6, 3, -1)"):
            with self.assertRaises(EvalError):
                env(src)


class TestHelIntrvl(unittest.TestCase):
    def test_documented_blocks_and_state(self):
        e = env("[i1, state] = helintrlv([1:12]', 3, 4, 1); "
                "i2 = helintrlv([13:24]', 3, 4, 1, state); "
                "v1 = state.value{1}; v2 = state.value{2}; "
                "v3 = state.value{3}")
        np.testing.assert_array_equal(
            arr(e, "i1").ravel(),
            [1, 0, 0, 2, 5, 0, 3, 6, 9, 4, 7, 10])
        np.testing.assert_array_equal(
            arr(e, "i2").ravel(),
            [13, 8, 11, 14, 17, 12, 15, 18, 21, 16, 19, 22])
        self.assertEqual(arr(e, "v1").size, 0)
        np.testing.assert_array_equal(arr(e, "v2"), [[8]])
        np.testing.assert_array_equal(arr(e, "v3"), [[11, 12]])

    def test_documented_pair_delay_ser_zero(self):
        e = env("col = 4; ngrp = 3; stp = 2; "
                "delayval = col*ngrp*ceil(stp*(col-1)/ngrp); "
                "len = col*ngrp; data = (1:len)'; "
                "dp = [data; zeros(delayval,1)]; "
                "[i1, ist] = helintrlv(dp(1:len)', col, ngrp, stp); "
                "[i2, ist] = helintrlv(dp(len+1:2*len)', col, ngrp, stp, ist); "
                "i3 = helintrlv(dp(2*len+1:end)', col, ngrp, stp, ist); "
                "[d1, dst] = heldeintrlv(i1, col, ngrp, stp); "
                "[d2, dst] = heldeintrlv(i2, col, ngrp, stp, dst); "
                "d3 = heldeintrlv(i3, col, ngrp, stp, dst); "
                "d0 = [d1; d2; d3]; "
                "tr = d0(delayval+1:end)'; "
                "[nerr, ser] = symerr(data, tr)")
        self.assertEqual(arr(e, "delayval").item(), 24)
        np.testing.assert_array_equal(arr(e, "tr"), arr(e, "data"))
        self.assertEqual(arr(e, "ser").item(), 0)

    def test_small_pair_and_errors(self):
        e = env("col = 3; ngrp = 4; stp = 1; len = 12; "
                "data = (1:12)'; dp = [data; zeros(12,1)]; "
                "[i1, ist] = helintrlv(dp(1:len)', col, ngrp, stp); "
                "i2 = helintrlv(dp(len+1:end)', col, ngrp, stp, ist); "
                "[d1, dst] = heldeintrlv(i1, col, ngrp, stp); "
                "d2 = heldeintrlv(i2, col, ngrp, stp, dst)")
        np.testing.assert_array_equal(arr(e, "d1"), np.zeros((12, 1)))
        np.testing.assert_array_equal(arr(e, "d2"), arr(e, "data"))
        for src in ("y = helintrlv((1:11)', 3, 4, 1)",
                    "y = heldeintrlv((1:12)', 3, 4, 0)",
                    "y = helintrlv((1:12)', 3, 0, 1)"):
            with self.assertRaises(EvalError):
                env(src)


if __name__ == "__main__":
    unittest.main()
