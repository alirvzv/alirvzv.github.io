#!/usr/bin/env python3
"""Guard for Plan-2 step 25: compiled evaluation order and the
non-short-circuit logical operators agree with the interpreter.

Differential probing (a disp()-ing user function makes order
observable) found three silent divergences before the fix:

* & and | were mapped to C &&/||, so they short-circuited.
  In MATLAB & and | evaluate both sides (only && and ||
  short-circuit): 0 & f(7) printed nothing compiled against
  the interpreter's 7, and 0 & (A(99)>0) returned 0 compiled
  against the interpreter's out-of-range error.
* C leaves function-argument order unspecified and gcc
  evaluates right to left: g(f(1),f(2)), A(f(1),f(2)),
  zeros(f(2),f(3)), f(2)^f(3) and mod(f(7),f(3)) all printed
  reversed. Indexed assignment reversed its subscripts too;
  the interpreter evaluates the value first, then subscripts
  left to right.
* zeros(f(2)) / ones(f(2)) / eye(f(2)) emitted the single
  dimension expression twice, printing the side effect twice.

The generator now comma-sequences operands and arguments into
fresh scope temps left to right (&& and || keep C's own
short-circuit), evaluates a single constructor dimension
once, and evaluates an indexed assignment's value before its
subscripts. A domain error on the right of & or | is now
reached and falls back to the interpreter, as in step 22.
"""
import contextlib
import io
import shutil
import unittest

from aot import run_aot
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")

F = "function y=f(a)\n disp(a);\n y=a;\nend\n"
G = "function y=g(a,b)\n y=a*10+b;\nend\n"

# name -> (source, value, printed lines); all compiled.
COMPILED = {
    "and_evaluates_rhs": (F + "r = 0 & f(7);", 0.0, ["7"]),
    "or_evaluates_rhs": (F + "r = 1 | f(7);", 1.0, ["7"]),
    "and_order": (F + "r = f(1) & f(2);", 1.0, ["1", "2"]),
    "or_order": (F + "r = f(1) | f(2);", 1.0, ["1", "2"]),
    "andand_short_circuits": (F + "r = 0 && f(7);", 0.0, []),
    "oror_short_circuits": (F + "r = 1 || f(7);", 1.0, []),
    "binop_order": (F + "r = f(1) + f(2);", 3.0, ["1", "2"]),
    "cmp_order": (F + "r = f(1) < f(2);", 1.0, ["1", "2"]),
    "call_args_order": (F + G + "r = g(f(1), f(2));", 12.0,
                        ["1", "2"]),
    "nested_call_order": (F + G + "r = g(g(f(1),f(2)),f(3));",
                          123.0, ["1", "2", "3"]),
    "index_order": (F + "A=[10 20;30 40]; r = A(f(1), f(2));",
                    20.0, ["1", "2"]),
    "dims_order": (F + "A=zeros(f(2), f(3)); r=numel(A);", 6.0,
                   ["2", "3"]),
    "zeros_single_dim_once": (F + "A=zeros(f(2)); r=numel(A);",
                              4.0, ["2"]),
    "ones_single_dim_once": (F + "A=ones(f(2)); r=sum(A);", 4.0,
                             ["2"]),
    "eye_single_dim_once": (F + "A=eye(f(2)); r=sum(A);", 2.0,
                            ["2"]),
    "iassign_value_first": (F + "A=zeros(1,3); A(f(2)) = f(9);"
                            " r=A(2);", 9.0, ["9", "2"]),
    "iassign2_value_first": (F + "A=zeros(2,2);"
                             " A(f(1),f(2)) = f(9); r=A(1,2);",
                             9.0, ["9", "1", "2"]),
    "pow_order": (F + "r = f(2) ^ f(3);", 8.0, ["2", "3"]),
    "call2_order": (F + "r = mod(f(7), f(3));", 1.0, ["7", "3"]),
    "while_args_order": (
        F + "function y=g(a,b)\n y=a<b;\nend\n"
        "i=0; while g(f(i),f(2))\n i=i+1;\nend\nr=i;",
        2.0, ["0", "2", "1", "2", "2", "2"]),
    "matrix_order": (F + "A=[f(1) f(2); f(3) f(4)]; r=sum(A);",
                     10.0, ["1", "2", "3", "4"]),
    "for_range_order": (F + "s=0; for i=f(1):f(2):f(5)\n"
                        " s=s+i;\nend\nr=s;", 9.0, ["1", "2", "5"]),
}

# The right side of & / | is reached, so its error is the
# interpreter's error, reproduced through the fallback.
FALLBACK_ERRORS = {
    "and_error_rhs": "A=[1 2]; r = 0 & (A(99)>0);",
    "or_error_rhs": "A=[1 2]; r = 1 | (A(99)>0);",
}

# A complex-domain right side now falls back (step 22) instead
# of being short-circuited away.
FALLBACK_VALUES = {
    "and_domain_rhs": ("r = 0 & (sqrt(-1) > 0);", 0.0),
    "or_domain_rhs": ("r = 1 | (sqrt(-1) > 0);", 1.0),
}


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestEvalOrder(unittest.TestCase):
    def test_compiled_order_and_output_agree(self):
        for name, (src, expected, lines) in COMPILED.items():
            with self.subTest(name=name):
                interp = run_source(src)
                self.assertEqual(
                    float(interp.env["r"].ravel()[0]), expected,
                    name)
                self.assertEqual(list(interp.output), lines, name)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    value, path = run_aot(src, "r", use_cache=False)
                self.assertEqual(path, "compiled", name)
                self.assertEqual(value, expected, name)
                self.assertEqual(buf.getvalue().splitlines(),
                                 lines, name)

    def test_logical_rhs_error_falls_back(self):
        for name, src in FALLBACK_ERRORS.items():
            with self.subTest(name=name):
                with self.assertRaises(Exception) as interp:
                    run_source(src)
                with self.assertRaises(Exception) as aot:
                    run_aot(src, "r", use_cache=False)
                self.assertEqual(str(aot.exception),
                                 str(interp.exception), name)

    def test_logical_domain_rhs_falls_back(self):
        for name, (src, expected) in FALLBACK_VALUES.items():
            with self.subTest(name=name):
                value, path = run_aot(src, "r", use_cache=False)
                self.assertEqual(path, "interpreter", name)
                self.assertEqual(value, expected, name)


if __name__ == "__main__":
    unittest.main()
