#!/usr/bin/env python3
"""Guard for Plan-2 step 31: the colon operator follows
MathWorks' published colon algorithm in both paths.

Differential probing against MathWorks' official colon
reference and the colon algorithm its tech support published
(tol = 2*eps*max(|a|,|b|); integer start/step counted exactly;
otherwise n = round((b-a)/step) backed off only on an overshoot
beyond tol; right endpoint snapped to b within tol; values
built symmetrically, first half from a, second half back from
the right endpoint, exact midpoint (a+c)/2) found the naive
floor((b-a)/step)+1 in both paths: 0:0.1:0.3 had three
elements ending at 0.2 where MATLAB gives four ending at
exactly 0.3, because 0.3/0.1 is 2.9999999999999996, and a
non-finite operand (1:Inf) crashed the interpreter with an
uncaught OverflowError where the algorithm returns a single
NaN. The reference also pins 0:0.1:1 as eleven elements ending
at 1 and 0:0.3:1 as not including 1.
"""
import math
import shutil
import unittest

from aot import run_aot
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def vec(src):
    return run_source(src).env["r"].ravel().tolist()


def scalar(src):
    return float(run_source(src).env["r"].ravel()[0])


class TestColonEndpoint(unittest.TestCase):
    def test_float_endpoint_included(self):
        self.assertEqual(vec("r = 0:0.1:0.3;"),
                         [0.0, 0.1, 0.19999999999999998, 0.3])
        self.assertEqual(scalar("r = length(0:0.1:0.3);"), 4.0)
        self.assertEqual(scalar("x = 0:0.1:0.3; r = x(end);"), 0.3)

    def test_mathworks_examples(self):
        out = vec("r = 0:0.1:1;")
        self.assertEqual(len(out), 11)
        self.assertEqual(out[-1], 1.0)
        self.assertEqual(out[7:], [0.7, 0.8, 0.9, 1.0])
        out = vec("r = 0:0.3:1;")
        self.assertEqual(len(out), 4)
        self.assertNotIn(1.0, out)
        self.assertEqual(vec("r = 10:-2:0;"),
                         [10.0, 8.0, 6.0, 4.0, 2.0, 0.0])

    def test_symmetric_build(self):
        self.assertEqual(scalar("x = -1:0.01:1; r = length(x);"),
                         201.0)
        self.assertEqual(scalar("x = -1:0.01:1; r = x(101);"), 0.0)
        self.assertEqual(scalar("x = -1:0.01:1; r = x(1) + x(end);"),
                         0.0)
        self.assertEqual(scalar("x = 0:0.1:1; r = x(8);"), 0.7)

    def test_integer_and_empty(self):
        self.assertEqual(vec("r = 1:5;"), [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(vec("r = 10:-3:0;"), [10.0, 7.0, 4.0, 1.0])
        self.assertEqual(vec("r = 1:2:10;"),
                         [1.0, 3.0, 5.0, 7.0, 9.0])
        self.assertEqual(scalar("r = length(5:1);"), 0.0)
        self.assertEqual(scalar("r = length(1:0:3);"), 0.0)
        self.assertEqual(scalar("r = length(3:0:1);"), 0.0)
        self.assertEqual(vec("r = 2:0.5:2;"), [2.0])

    def test_nonfinite_is_single_nan(self):
        for src in ("r = 1:1/0;", "r = 0/0:5;", "r = 1:0/0:5;",
                    "r = 5:-1:1/0;"):
            out = vec(src)
            self.assertEqual(len(out), 1, src)
            self.assertTrue(math.isnan(out[0]), src)

    def test_for_loop_iterates_the_vector(self):
        self.assertEqual(
            scalar("s=0; c=0; for i=0:0.1:0.3 s=s+i; c=c+1; end "
                   "r=c*100+s;"), 400.6)
        self.assertEqual(
            scalar("c=0; for i=1:1/0 c=c+1; end r=c;"), 1.0)
        self.assertEqual(
            scalar("c=0; m=9; for i=-1:0.01:1 c=c+1; "
                   "if c==101 m=i; end end r=c*1000+m;"), 201000.0)


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestCompiledColonAgrees(unittest.TestCase):
    def test_compiled_matches_interpreter(self):
        for src in (
                "s=0; c=0; for i=0:0.1:0.3 s=s+i; c=c+1; end "
                "r=c*100+s;",
                "s=0; for i=0:0.1:1 s=s*10+i; end r=s;",
                "s=0; c=0; for i=-1:0.01:1 s=s+i; c=c+1; end "
                "r=c*1000+s;",
                "c=0; for i=1:1/0 c=c+1; end r=c;",
                "s=0; for i=10:-3:0 s=s*10+i; end r=s;",
                "s=0; for i=0:0.3:1 s=s*10+i; end r=s;",
                "s=0; for i=1:3 s=s+i; end r=s;"):
            got, path = run_aot(src, "r", use_cache=False)
            self.assertEqual(path, "compiled", src)
            self.assertEqual(float(got), scalar(src), src)


if __name__ == "__main__":
    unittest.main()
