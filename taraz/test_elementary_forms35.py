#!/usr/bin/env python3
"""Guard for Plan-2 step 35: documented elementary forms that a real
MATLAB script uses but Taraz rejected or crashed on.

Differential probing against MathWorks' documented forms found:
dot/cross/pow2 undefined; [F,E] = log2(X) rejected (one output
declared); [G,C,D] = gcd(A,B) rejected; floor/ceil/fix on complex
input escaped as an uncaught numpy TypeError instead of treating
real and imaginary parts independently.  Expected values below are
MathWorks' own documented examples (dot/cross matrices, the log2
dissection table, fix of a complex row) or exact closed forms.
"""
import math
import unittest

from mr import EvalError, run_source


def val(src, name="r"):
    return run_source(src).env[name]


def row(src):
    return val(src).ravel().tolist()


class TestDotCross(unittest.TestCase):
    def test_dot_vectors_and_complex(self):
        self.assertEqual(row("r = dot([1 2 3], [4 5 6]);"), [32.0])
        # row against column: vectors are treated as column vectors
        self.assertEqual(row("r = dot([1 2 3], [4; 5; 6]);"), [32.0])
        # first argument is conjugated: conj(1+i)*(1+i) = 2
        self.assertEqual(row("r = dot([1+1i 2], [1+1i 3]);"),
                         [8 + 0j])

    def test_dot_matrices_documented(self):
        # MathWorks example: column dots 54 57 54, row dots start 46
        src = ("A = [1 2 3; 4 5 6; 7 8 9];"
               "B = [9 8 7; 6 5 4; 3 2 1]; r = dot(A, B);")
        self.assertEqual(row(src), [54.0, 57.0, 54.0])
        self.assertEqual(val(src.replace("dot(A, B)", "dot(A, B, 2)"))
                         .ravel().tolist(), [46.0, 73.0, 46.0])
        # dim beyond ndims returns conj(A).*B (documented)
        self.assertEqual(row("r = dot([1+1i 2], [3 4], 3);"),
                         [3 - 3j, 8 + 0j])

    def test_dot_extreme_cancellation(self):
        # exact 0; double products overflow to Inf - Inf = NaN
        self.assertEqual(
            row("r = dot([1e200 1e200], [1e200 -1e200]);"), [0.0])
        self.assertEqual(row("r = dot([], []);"), [0.0])
        with self.assertRaises(EvalError):
            run_source("r = dot([1 2], [1 2 3]);")

    def test_cross_documented_forms(self):
        self.assertEqual(row("r = cross([1 0 0], [0 1 0]);"),
                         [0.0, 0.0, 1.0])
        self.assertEqual(
            val("r = cross([1; 2; 3], [4; 5; 6]);").ravel().tolist(),
            [-3.0, 6.0, -3.0])
        # rows as vectors with dim = 2; default finds the size-3 dim
        src = "A = [1 0 0; 0 1 0]; B = [0 1 0; 0 0 1]; r = cross(A, B);"
        self.assertEqual(val(src).tolist(),
                         [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        self.assertEqual(val(src.replace("cross(A, B)",
                                         "cross(A, B, 2)")).tolist(),
                         [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        # exact 0 by cancellation at extreme scale
        self.assertEqual(
            row("r = cross([1e200 1e200 0], [1 1 0]);"), [0.0, 0.0, 0.0])
        with self.assertRaises(EvalError):
            run_source("r = cross([1 2], [3 4]);")
        with self.assertRaises(EvalError):
            run_source("r = cross([1 0 0], [0 1 0], 3);")


class TestPow2Log2(unittest.TestCase):
    def test_pow2_forms(self):
        self.assertEqual(row("r = pow2([0 1 10 -1]);"),
                         [1.0, 2.0, 1024.0, 0.5])
        # two-input form scales by 2^fix(E), E truncated toward zero
        self.assertEqual(row("r = pow2(1.5, 10);"), [1536.0])
        self.assertEqual(row("r = pow2([1 2], [2.9 -2.9]);"),
                         [4.0, 0.5])
        self.assertEqual(row("r = pow2(1024);"), [math.inf])
        self.assertEqual(row("r = pow2(0, 100000);"), [0.0])
        self.assertEqual(row("r = pow2(1, -100000);"), [0.0])
        with self.assertRaises(EvalError):
            run_source("r = pow2(1+1i, 2);")

    def test_log2_dissection_documented(self):
        # MathWorks table: X = [1 pi -3 eps realmax realmin]
        env = run_source(
            "[f, e] = log2([1 pi -3 eps realmax realmin]);").env
        f = env["f"].ravel().tolist()
        e = env["e"].ravel().tolist()
        self.assertEqual(e, [1.0, 2.0, 2.0, -51.0, 1024.0, -1021.0])
        self.assertEqual(f[0], 0.5)
        self.assertEqual(f[2], -0.75)
        self.assertEqual(f[3], 0.5)
        self.assertEqual(f[5], 0.5)
        self.assertTrue(all(0.5 <= abs(v) < 1 for v in f))

    def test_log2_dissection_edges(self):
        env = run_source("[f, e] = log2([0 inf -inf nan]);").env
        f = env["f"].ravel().tolist()
        e = env["e"].ravel().tolist()
        self.assertEqual(f[0], 0.0)
        self.assertEqual(f[1], math.inf)
        self.assertEqual(f[2], -math.inf)
        self.assertTrue(math.isnan(f[3]))
        self.assertEqual(e, [0.0, 0.0, 0.0, 0.0])
        # single-output form is unchanged, complex included
        self.assertEqual(row("r = log2(1024);"), [10.0])
        self.assertAlmostEqual(row("r = log2(-8);")[0],
                               3 + 4.532360141827194j)
        with self.assertRaises(EvalError):
            run_source("[f, e] = log2(2-1i);")


class TestGcdBezout(unittest.TestCase):
    def test_bezout_identity(self):
        env = run_source("[g, c, d] = gcd(12, 18);").env
        g, c, d = (env[k][0, 0] for k in "gcd")
        self.assertEqual(g, 6.0)
        self.assertEqual(12 * c + 18 * d, g)
        env = run_source("[g, c, d] = gcd([12 -30 0 7], [18 45 5 0]);").env
        g = env["g"].ravel().tolist()
        c = env["c"].ravel().tolist()
        d = env["d"].ravel().tolist()
        self.assertEqual(g, [6.0, 15.0, 5.0, 7.0])
        for a, b, gi, ci, di in zip([12, -30, 0, 7], [18, 45, 5, 0],
                                    g, c, d):
            self.assertEqual(a * ci + b * di, gi)
        # scalar expansion and the gcd(0,0) convention
        self.assertEqual(row("r = gcd([12 18], 6);"), [6.0, 6.0])
        env = run_source("[g, c, d] = gcd(0, 0);").env
        self.assertEqual(env["g"][0, 0], 0.0)
        self.assertEqual(0 * env["c"][0, 0] + 0 * env["d"][0, 0], 0.0)

    def test_gcd_rejects_noninteger(self):
        with self.assertRaises(EvalError):
            run_source("r = gcd(12.5, 5);")
        with self.assertRaises(EvalError):
            run_source("r = lcm(4.5, 6);")


class TestComplexRounding(unittest.TestCase):
    def test_floor_ceil_fix_complex(self):
        # MathWorks fix example, and floor/ceil component-wise
        self.assertEqual(
            row("r = fix([1.4+2.3i 3.1-2.2i -5.3+10.9i]);"),
            [1 + 2j, 3 - 2j, -5 + 10j])
        self.assertEqual(row("r = floor([-1.9-0.2i 2.4+3.6i]);"),
                         [-2 - 1j, 2 + 3j])
        self.assertEqual(row("r = ceil([-1.9-0.2i 2.4+3.6i]);"),
                         [-1 + 0j, 3 + 4j])
        # real behaviour unchanged
        self.assertEqual(row("r = floor([2.9 -2.1]);"), [2.0, -3.0])
        self.assertEqual(row("r = ceil([2.1 -2.9]);"), [3.0, -2.0])
        self.assertEqual(row("r = fix([1.9 -1.9]);"), [1.0, -1.0])


if __name__ == "__main__":
    unittest.main()
