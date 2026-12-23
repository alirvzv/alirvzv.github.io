#!/usr/bin/env python3
"""Guard for Plan-2 step 95: linear block coding.

encode, decode, hammgen, cyclpoly, cyclgen, gen2par,
syndtable and gfweight were all undefined, so the documented
MathWorks workflows (hammgen -> encode 'hamming/binary' ->
decode; cyclpoly -> cyclgen -> syndtable -> encode
'cyclic/binary' -> decode with trt; gen2par both ways) died
at the first call.

Witnesses are the documented MathWorks examples.
hammgen(3) parity-check and generator matrices, and
hammgen(4,'1+D+D^4'), are the hammgen reference page values;
the generator matrix is [P I] with parity bits first.
cyclpoly(15,4,'all') rows and its 'max' row and the empty
cyclpoly(15,4,3) are the cyclpoly reference page values
(coefficients in ascending powers); cyclpoly(15,5) is
1+x^5+x^10 from the Block Codes page, and cyclgen(7,
cyclpoly(7,4)) matrices plus the 'nonsys' parity-check
matrix are the cyclgen reference page values, as is
cyclgen(7,'1+x^2+x^3+x^4').  The [6,4] cyclic example of
the Block Codes page: message rows [1 0 0 1; 1 0 1 0;
1 0 1 1] encode to [1 1 1 0 0 1; 0 0 1 0 1 0;
0 1 1 0 1 1], the same bits as a column vector encode to
the concatenated column, and decimal [9;5;13] (leftmost
bit least significant) encodes to [39;20;54].  The
syndtable page example: received [1 0 0 1 1 1 1] has
syndrome [0 1 1] (decimal 3, leftmost bit most
significant), correction row trt(4,:) = [0 0 0 0 1 0 0]
and corrected code [1 0 0 1 0 1 1].  gfweight of the
(7,4) cyclic code is 3 by generator matrix, parity-check
matrix, generator polynomial and '1+x2+x3'.
"""
import itertools
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


HAMM_H = [[1, 0, 0, 1, 0, 1, 1],
          [0, 1, 0, 1, 1, 1, 0],
          [0, 0, 1, 0, 1, 1, 1]]
HAMM_G = [[1, 1, 0, 1, 0, 0, 0],
          [0, 1, 1, 0, 1, 0, 0],
          [1, 1, 1, 0, 0, 1, 0],
          [1, 0, 1, 0, 0, 0, 1]]


class TestHammgen(unittest.TestCase):
    def test_documented_m3(self):
        e = env("[h, g, n, k] = hammgen(3)")
        np.testing.assert_array_equal(arr(e, "h"), HAMM_H)
        np.testing.assert_array_equal(arr(e, "g"), HAMM_G)
        self.assertEqual(arr(e, "n").item(), 7)
        self.assertEqual(arr(e, "k").item(), 4)

    def test_documented_m4_primitive_text_and_vector(self):
        e = env("h1 = hammgen(4, '1+D+D^4'); "
                "h2 = hammgen(4, [1 1 0 0 1]); "
                "h3 = hammgen(4)")
        want = [[1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1],
                [0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0],
                [0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0],
                [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1]]
        np.testing.assert_array_equal(arr(e, "h1"), want)
        np.testing.assert_array_equal(arr(e, "h2"), want)
        # default primitive polynomial for GF(16) is 1+D+D^4
        np.testing.assert_array_equal(arr(e, "h3"), want)

    def test_other_primitive_differs_and_nonprimitive(self):
        e = env("h2 = hammgen(4, '1+D^3+D^4')")
        # alpha^4 = 1 + alpha^3 for 1+D^3+D^4
        np.testing.assert_array_equal(
            arr(e, "h2")[:, 4], [1, 0, 0, 1])
        with self.assertRaises(EvalError):
            env("h = hammgen(3, [1 1 1 1])")
        with self.assertRaises(EvalError):
            env("h = hammgen(1)")


class TestCyclpoly(unittest.TestCase):
    def test_documented_15_4_all_max_empty(self):
        e = env("c1 = cyclpoly(15, 4, 'all'); "
                "c2 = cyclpoly(15, 4, 'max'); "
                "c3 = cyclpoly(15, 4, 3); "
                "s = size(c3)")
        np.testing.assert_array_equal(arr(e, "c1"), [
            [1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1],
            [1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1],
            [1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1]])
        np.testing.assert_array_equal(
            arr(e, "c2"),
            [[1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1]])
        self.assertEqual(arr(e, "c3").size, 0)

    def test_defaults(self):
        e = env("a = cyclpoly(7, 4); "
                "b = cyclpoly(7, 4, 'all'); "
                "c = cyclpoly(15, 5); "
                "d = cyclpoly(6, 4); "
                "f = cyclpoly(15, 4, 'min')")
        np.testing.assert_array_equal(arr(e, "a"), [[1, 0, 1, 1]])
        np.testing.assert_array_equal(
            arr(e, "b"), [[1, 0, 1, 1], [1, 1, 0, 1]])
        np.testing.assert_array_equal(
            arr(e, "c"), [[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]])
        np.testing.assert_array_equal(arr(e, "d"), [[1, 0, 1]])
        np.testing.assert_array_equal(
            arr(e, "f"),
            [[1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1]])


class TestCyclgenGen2par(unittest.TestCase):
    def test_documented_cyclgen(self):
        e = env("[parmat, genmat, k] = "
                "cyclgen(7, cyclpoly(7, 4)); "
                "parmatn = cyclgen(7, cyclpoly(7, 4), 'nonsys'); "
                "[pn, gn] = cyclgen(7, [1 0 1 1], 'nonsys')")
        np.testing.assert_array_equal(arr(e, "parmat"), [
            [1, 0, 0, 1, 1, 1, 0],
            [0, 1, 0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1, 0, 1]])
        np.testing.assert_array_equal(arr(e, "genmat"), [
            [1, 0, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 1, 0, 0],
            [1, 1, 0, 0, 0, 1, 0],
            [0, 1, 1, 0, 0, 0, 1]])
        self.assertEqual(arr(e, "k").item(), 4)
        np.testing.assert_array_equal(arr(e, "parmatn"), [
            [1, 1, 1, 0, 1, 0, 0],
            [0, 1, 1, 1, 0, 1, 0],
            [0, 0, 1, 1, 1, 0, 1]])
        # nonsystematic generator rows are shifts of g itself
        np.testing.assert_array_equal(arr(e, "gn"), [
            [1, 0, 1, 1, 0, 0, 0],
            [0, 1, 0, 1, 1, 0, 0],
            [0, 0, 1, 0, 1, 1, 0],
            [0, 0, 0, 1, 0, 1, 1]])
        # orthogonality of the nonsystematic pair
        prod = arr(e, "gn") @ arr(e, "pn").T % 2
        np.testing.assert_array_equal(prod, np.zeros((4, 3)))

    def test_documented_text_poly(self):
        e = env("parmat2 = cyclgen(7, '1 + x^2 + x^3 + x^4')")
        np.testing.assert_array_equal(arr(e, "parmat2"), [
            [1, 0, 0, 0, 1, 1, 0],
            [0, 1, 0, 0, 0, 1, 1],
            [0, 0, 1, 0, 1, 1, 1],
            [0, 0, 0, 1, 1, 0, 1]])

    def test_bad_poly_rejected(self):
        with self.assertRaises(EvalError):
            env("h = cyclgen(7, [1 1 1 1])")

    def test_gen2par_both_ways(self):
        e = env("parmat = hammgen(3); "
                "genmat = gen2par(parmat); "
                "parmat2 = gen2par(genmat); "
                "g2 = [eye(4) [1 1 0; 0 1 1; 1 1 1; 1 0 1]]; "
                "h2 = gen2par(g2); g3 = gen2par(h2)")
        np.testing.assert_array_equal(arr(e, "genmat"), HAMM_G)
        np.testing.assert_array_equal(arr(e, "parmat2"), HAMM_H)
        np.testing.assert_array_equal(arr(e, "h2"), [
            [1, 0, 1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0, 1, 0],
            [0, 1, 1, 1, 0, 0, 1]])
        np.testing.assert_array_equal(
            arr(e, "g3"),
            np.hstack([np.eye(4),
                       [[1, 1, 0], [0, 1, 1],
                        [1, 1, 1], [1, 0, 1]]]))
        with self.assertRaises(EvalError):
            env("h = gen2par([1 1 0 1; 0 1 1 0])")


class TestSyndtableGfweight(unittest.TestCase):
    def test_documented_syndrome_example(self):
        e = env("parmat = hammgen(3); trt = syndtable(parmat); "
                "recd = [1 0 0 1 1 1 1]; "
                "syndrome = rem(recd * parmat', 2); "
                "corrvect = trt(4, :); "
                "correctedcode = rem(corrvect + recd, 2); "
                "s = size(trt)")
        np.testing.assert_array_equal(
            arr(e, "syndrome"), [[0, 1, 1]])
        np.testing.assert_array_equal(
            arr(e, "corrvect"), [[0, 0, 0, 0, 1, 0, 0]])
        np.testing.assert_array_equal(
            arr(e, "correctedcode"), [[1, 0, 0, 1, 0, 1, 1]])
        np.testing.assert_array_equal(arr(e, "s"), [[8, 7]])
        np.testing.assert_array_equal(
            arr(e, "trt")[0], np.zeros(7))

    def test_syndtable_rows_are_min_weight_leaders(self):
        e = env("parmat = cyclgen(7, cyclpoly(7, 3)); "
                "trt = syndtable(parmat)")
        h = arr(e, "parmat")
        trt = arr(e, "trt")
        self.assertEqual(trt.shape, (16, 7))
        for r in range(16):
            syn = trt[r] @ h.T % 2
            value = 0
            for bit in syn:
                value = value * 2 + int(bit)
            self.assertEqual(value, r)
            # no lighter pattern has this syndrome
            weight = int(trt[r].sum())
            for w in range(weight):
                for pos in itertools.combinations(range(7), w):
                    pat = np.zeros(7)
                    pat[list(pos)] = 1
                    s2 = pat @ h.T % 2
                    v2 = 0
                    for bit in s2:
                        v2 = v2 * 2 + int(bit)
                    self.assertNotEqual(v2, r)

    def test_gfweight_documented_forms(self):
        e = env("n = 7; genpoly = cyclpoly(n, 4); "
                "[parmat, genmat] = cyclgen(n, genpoly); "
                "wts = [gfweight(genmat, 'gen') "
                "gfweight(parmat, 'par') "
                "gfweight(genpoly, n) "
                "gfweight('1+x2+x3', n) gfweight(genmat)]")
        np.testing.assert_array_equal(
            arr(e, "wts"), [[3, 3, 3, 3, 3]])


class TestEncodeDecode(unittest.TestCase):
    def test_documented_cyclic_6_4_all_formats(self):
        e = env("msg = [1 0 0 1; 1 0 1 0; 1 0 1 1]; "
                "cw = encode(msg, 6, 4, 'cyclic'); "
                "msgv = [1 0 0 1 1 0 1 0 1 0 1 1]'; "
                "cwv = encode(msgv, 6, 4, 'cyclic'); "
                "cwd = encode([9; 5; 13], 6, 4, "
                "'cyclic/decimal'); "
                "back = decode(cw, 6, 4, 'cyclic'); "
                "backd = decode(cwd, 6, 4, 'cyclic/decimal')")
        np.testing.assert_array_equal(arr(e, "cw"), [
            [1, 1, 1, 0, 0, 1],
            [0, 0, 1, 0, 1, 0],
            [0, 1, 1, 0, 1, 1]])
        np.testing.assert_array_equal(
            arr(e, "cwv").ravel(),
            [1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0,
             0, 1, 1, 0, 1, 1])
        np.testing.assert_array_equal(
            arr(e, "cwd").ravel(), [39, 20, 54])
        np.testing.assert_array_equal(arr(e, "back"), arr(e, "msg"))
        np.testing.assert_array_equal(
            arr(e, "backd").ravel(), [9, 5, 13])

    def test_hamming_roundtrip_one_error_and_outputs(self):
        e = env("rng(11); data = randi([0 1], 11, 1); "
                "enc = encode(data, 15, 11, 'hamming/binary'); "
                "enc(4) = 1 - enc(4); "
                "[dec, err, ccode, cerr] = "
                "decode(enc, 15, 11, 'hamming/binary'); "
                "clean = encode([1 0 0 1], 7, 4, 'hamming'); "
                "[m2, e2] = decode(clean, 7, 4)")
        np.testing.assert_array_equal(arr(e, "dec"), arr(e, "data"))
        np.testing.assert_array_equal(arr(e, "err"), [[1]])
        np.testing.assert_array_equal(arr(e, "cerr"), [[1]])
        # parity first, message last: [1 0 0 1] * hammgen G
        np.testing.assert_array_equal(
            arr(e, "clean"), [[0, 1, 1, 1, 0, 0, 1]])
        np.testing.assert_array_equal(arr(e, "m2"), [[1, 0, 0, 1]])
        np.testing.assert_array_equal(arr(e, "e2"), [[0]])

    def test_linear_and_cyclic_with_trt_correct_errors(self):
        e = env("n = 7; k = 3; data = [1; 0; 1]; "
                "pol = cyclpoly(n, k); "
                "parmat = cyclgen(n, pol); "
                "genmat = gen2par(parmat); "
                "enc = encode(data, n, k, 'linear/binary', "
                "genmat); "
                "enc(2) = 1 - enc(2); "
                "dec = decode(enc, n, k, 'linear/binary', "
                "genmat); "
                # BCH [15,5,7] generator polynomial, the
                # documented bchgenpoly(15,5) value; the
                # cyclpoly(15,5) trinomial code has dmin 3
                # and cannot correct three errors
                "genpoly = [1 0 1 0 0 1 1 0 1 1 1]; "
                "pm = cyclgen(15, genpoly); "
                "trt = syndtable(pm); "
                "d2 = [1; 0; 1; 1; 0]; "
                "e2 = encode(d2, 15, 5, 'cyclic/binary', "
                "genpoly); "
                "e2([2 7 13]) = 1 - e2([2 7 13]); "
                "[dec2, err2] = decode(e2, 15, 5, "
                "'cyclic/binary', genpoly, trt)")
        np.testing.assert_array_equal(arr(e, "dec"), arr(e, "data"))
        np.testing.assert_array_equal(arr(e, "dec2"), arr(e, "d2"))
        np.testing.assert_array_equal(arr(e, "err2"), [[1]])

    def test_padding_added_and_decimal_hamming(self):
        e = env("[cw, added] = encode([1 0 1 0 1], 7, 4, "
                "'hamming'); "
                "cd = encode([9 5], 7, 4, 'hamming/decimal'); "
                "cb = encode([1 0 0 1; 1 0 1 0], 7, 4, "
                "'hamming/binary'); "
                "md = decode(cd, 7, 4, 'hamming/decimal')")
        self.assertEqual(arr(e, "added").item(), 3)
        self.assertEqual(arr(e, "cw").size, 14)
        # decimal 9 = bits [1 0 0 1] LSB first, code bits
        # [0 1 1 1 0 0 1] read LSB first = 2+4+8+64 = 78
        self.assertEqual(arr(e, "cd").ravel()[0], 78)
        np.testing.assert_array_equal(arr(e, "md").ravel(), [9, 5])

    def test_bad_method_and_sizes_rejected(self):
        with self.assertRaises(EvalError):
            env("c = encode([1 0 0 1], 7, 4, 'bogus')")
        with self.assertRaises(EvalError):
            env("c = encode([1 0 0 1], 7, 3, 'hamming')")
        with self.assertRaises(EvalError):
            env("c = encode([1 0 0 1], 7, 4, 'linear')")
        with self.assertRaises(EvalError):
            env("c = encode([1 0 2 1], 7, 4, 'hamming')")


if __name__ == "__main__":
    unittest.main()
