#!/usr/bin/env python3
"""Guard for Plan-2 step 30: round() is the exact nearest integer,
and decimal round(A, n) treats a scaled value one ulp below a
halfway point as the documented decimal tie.

Differential probing (131 scalar/array programs, compiled subset
against interpreter) found the interpreter's classic
sign*floor(abs+0.5) double-rounding where the compiled C round()
does not: round(0.49999999999999994) was 1 although that double
is below 0.5 (its +0.5 rounds up to 1.0), and
round(4503599627370497) was one too large although 2^52+1 is
already an integer.  The same probe against MathWorks' official
round reference found round(1.015:5.015, 2) giving 1.01..5.01
where the reference (R2022a consistent ties) gives 1.02..5.02:
every scaled element lands one ulp below its tie.  The reference
also pins the other side: 2.05-eps(2.05) scaled lands two ulps
below its tie and round(..., 1) is 2, and (112.05-110) scaled
lands eight ulps below and also rounds to 2.  Plain round(X)
stays exact with no tie tolerance, as C round and the compiled
path already were.
"""
import math
import shutil
import unittest

from aot import run_aot
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def value(src):
    return run_source(src).env["r"]


def scalar(src):
    return float(value(src).ravel()[0])


class TestRoundExactNearest(unittest.TestCase):
    def test_just_below_half_rounds_down(self):
        self.assertEqual(scalar("r = round(0.49999999999999994);"), 0.0)
        self.assertEqual(scalar("r = round(-0.49999999999999994);"), 0.0)
        self.assertEqual(scalar("r = round(0.49999999999999994, 0);"), 0.0)
        self.assertEqual(scalar("r = round(2.4999999999999996);"), 2.0)

    def test_large_integer_is_unchanged(self):
        self.assertEqual(scalar("r = round(4503599627370497);"),
                         4503599627370497.0)
        self.assertEqual(scalar("r = round(-4503599627370497);"),
                         -4503599627370497.0)
        self.assertEqual(scalar("r = round(9007199254740992);"),
                         9007199254740992.0)

    def test_ties_still_away_from_zero(self):
        for src, want in (("r = round(0.5);", 1.0),
                          ("r = round(2.5);", 3.0),
                          ("r = round(-2.5);", -3.0),
                          ("r = round(3.5);", 4.0),
                          ("r = round(2.11);", 2.0),
                          ("r = round(0.78);", 1.0)):
            self.assertEqual(scalar(src), want, src)

    def test_mathworks_matrix_example(self):
        out = value("X = [2.11 3.5; -3.5 0.78]; r = round(X);")
        self.assertEqual(out.tolist(), [[2.0, 4.0], [-4.0, 1.0]])

    def test_special_values_and_signed_zero(self):
        self.assertEqual(scalar("r = round(1/0);"), math.inf)
        self.assertEqual(scalar("r = round(-1/0);"), -math.inf)
        self.assertTrue(math.isnan(scalar("r = round(0/0);")))
        self.assertEqual(scalar("r = 1/round(-0);"), math.inf)
        self.assertEqual(scalar("r = 1/round(-0.4);"), -math.inf)
        self.assertEqual(complex(value("r = round(2.5 + 3.5i);").ravel()[0]),
                         3 + 4j)


class TestRoundDecimalTie(unittest.TestCase):
    def test_mathworks_consistent_ties_example(self):
        out = value("X = 1.015:5.015; r = round(X, 2);")
        self.assertEqual(out.ravel().tolist(),
                         [1.02, 2.02, 3.02, 4.02, 5.02])

    def test_mathworks_within_and_outside_roundoff(self):
        self.assertEqual(scalar("x = 2.05; r = round(x, 1);"), 2.1)
        self.assertEqual(scalar("x = 2.05 - eps(2.05); r = round(x, 1);"),
                         2.0)
        self.assertEqual(scalar("x = 112.05 - 110; r = round(x, 1);"), 2.0)

    def test_mathworks_other_examples(self):
        self.assertEqual(scalar("r = round(pi, 3);"), 3.142)
        self.assertEqual(scalar("r = round(863178137, -2);"), 863178100.0)

    def test_decimal_ties_one_ulp_below(self):
        self.assertEqual(scalar("r = round(0.285, 2);"), 0.29)
        self.assertEqual(scalar("r = round(1.005, 2);"), 1.01)
        self.assertEqual(scalar("r = round(2.675, 2);"), 2.68)
        self.assertEqual(scalar("r = round(-0.285, 2);"), -0.29)
        self.assertEqual(scalar("r = round(123.456, 2);"), 123.46)
        self.assertEqual(scalar("r = round(15, -1);"), 20.0)


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestCompiledRoundAgrees(unittest.TestCase):
    def test_compiled_matches_interpreter(self):
        for src in ("r = round(0.49999999999999994);",
                    "r = round(-0.49999999999999994);",
                    "r = round(4503599627370497);",
                    "r = round(2.5);",
                    "r = round(-0.4);",
                    "s = 0; for i = 1:5\n s = s + round(i - 0.5);\nend\n"
                    "r = s;"):
            got, path = run_aot(src, "r", use_cache=False)
            self.assertEqual(path, "compiled", src)
            self.assertEqual(float(got), scalar(src), src)


if __name__ == "__main__":
    unittest.main()
