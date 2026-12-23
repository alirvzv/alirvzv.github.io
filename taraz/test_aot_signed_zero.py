#!/usr/bin/env python3
"""Guard for Plan-2 step 29: signed-zero agreement between the
compiled AOT subset and the interpreter.

Differential probing (64 scalar/array programs) found the
compiled path flipping the sign of zero where the interpreter
does not: C fmin(0,-0) is -0 and fmax(-0,0) is +0, while the
interpreter's element-wise min/max take the first argument on
a tie (step 28), so 1/min(0,-0) was -Inf compiled against +Inf
interpreted; C round(-0) is -0 while the interpreter's
sign(x)*floor(abs(x)+0.5) gives +0. The boundary rule is that
compilation never changes behaviour, so min/max/round compile
through helpers with the interpreter's tie and zero rules.
Every other signed-zero path probed (sum/trace of -0s, array
arithmetic, floor/ceil/sin/tan/atan of -0, (-0)^k, min/max with
NaN) already agreed and is pinned here.
"""
import math
import shutil
import unittest

from aot import run_aot
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def signbit(value):
    return math.copysign(1.0, float(value)) < 0


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestCompiledSignedZero(unittest.TestCase):
    def check(self, src):
        value, path = run_aot(src, "r", use_cache=False)
        self.assertEqual(path, "compiled", src)
        expected = run_source(src).env["r"].ravel()[0]
        if math.isnan(float(expected)):
            self.assertTrue(math.isnan(value), src)
        else:
            self.assertEqual(float(value), float(expected), src)
            self.assertEqual(signbit(value), signbit(expected),
                             f"{src}: sign of zero differs")

    def test_min_max_tie_takes_first(self):
        for src in ("r = min(0, -0);", "r = min(-0, 0);",
                    "r = max(0, -0);", "r = max(-0, 0);",
                    "r = min(-0, -0);", "r = max(-0, -0);",
                    "r = 1/min(0, -0);", "r = 1/max(-0, 0);",
                    "s = 0; for i = 1:3\n s = min(s, -0);\nend\n"
                    "r = 1/s;",
                    "function y = f(x)\n y = min(x, -0);\nend\n"
                    "r = 1/f(0);"):
            self.check(src)

    def test_min_max_nan_still_omitted(self):
        for src in ("x = 0/0; r = min(x, -0);",
                    "x = 0/0; r = min(-0, x);",
                    "x = 0/0; r = max(x, -0);",
                    "x = 0/0; r = max(-0, x);",
                    "r = min(3, -2);", "r = max(3, -2);"):
            self.check(src)

    def test_round_zero_is_positive(self):
        for src in ("r = round(-0);", "r = round(0);",
                    "r = 1/round(-0);", "r = round(-0.4);",
                    "r = round(2.5);", "r = round(-2.5);"):
            self.check(src)

    def test_signed_zero_paths_that_already_agreed(self):
        for src in ("A = [-0 -0]; r = sum(A);",
                    "A = [-0 -0; -0 -0]; r = trace(A);",
                    "A = [-0]; B = A + A; r = B(1);",
                    "A = [-0]; B = A - A; r = B(1);",
                    "A = [-0]; B = -A; r = B(1);",
                    "r = -0 + -0;", "r = -0 + 0;", "r = -0 - 0;",
                    "r = floor(-0);", "r = ceil(-0);",
                    "r = sin(-0);", "r = tan(-0);", "r = atan(-0);",
                    "r = (-0)^3;", "r = (-0)^2;", "r = sqrt(-0);",
                    "r = sign(-0);", "r = abs(-0);"):
            self.check(src)


if __name__ == "__main__":
    unittest.main()
