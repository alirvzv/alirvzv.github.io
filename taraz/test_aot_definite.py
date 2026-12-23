#!/usr/bin/env python3
"""Guard for Plan-2 step 24: a compiled scalar read requires
definite assignment, as the interpreter does.

Before the fix C locals started at 0.0 and a read compiled for
any name assigned anywhere in the scope, so differential
probing (30 cases) found 20 silent divergences: a
never-assigned name, a read before its assignment, a name
assigned only in a branch that does not run or a loop that is
empty, a loop-top read of a name assigned at the loop's
bottom, a function reading a script variable or its own
unassigned output, and eps/realmax/ans/end read as 0
(A(end/3+1) read A(1) instead of A(2)). The generator now
tracks definite assignment at each program point and falls
back to the interpreter for every other scalar read, so the
exact error or value is the interpreter's.
"""
import os
import shutil
import tempfile
import unittest

from aot import AotUnsupported, build_standalone, run_aot, transpile
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")

# Each diverged before the fix: compiled silently, reading the
# C local's initial 0.0 (or a wrong element, for end_arith).
FALLBACK_ERRORS = {
    "never_assigned": "r=q+1;",
    "read_before_assign": "r=x; x=5;",
    "branch_only": "if 0\n x=5;\nend\nr=x;",
    "loop_only_after": "for i=1:0\n x=5;\nend\nr=x;",
    "while_only_after": "i=0; while i<0\n x=5; i=1;\nend\nr=x;",
    "loop_top_read_bottom_assign":
        "s=0; for i=1:3\n s=s+x; x=i;\nend\nr=s;",
    "fn_reads_script":
        "x=10;\nfunction y=f(a)\n y=a+x;\nend\nr=f(1);",
    "fn_local_before_assign":
        "function y=f(a)\n y=z+1; z=5;\nend\nr=f(1);",
    "fn_output_self_read":
        "function y=f(a)\n y=y+1;\nend\nr=f(1);",
    "ans_read": "2+3;\nr=ans;",
    "self_assign_undef": "x=x+1; r=x;",
    "cond_undef": "r=0; if q\n r=1;\nend",
    "while_cond_undef": "while q\n r=1;\nend\nr=2;",
    "for_bound_undef": "s=0; for i=1:n\n s=s+i;\nend\nr=s;",
    "disp_undef": "disp(q); r=1;",
    "matrix_elem_undef": "A=[1 q]; r=sum(A);",
    "zeros_dim_undef": "A=zeros(n,2); r=numel(A);",
}

# Fall back and take the interpreter's value, not 0.
FALLBACK_VALUES = {
    "eps_read": ("r=eps>0;", 1.0),
    "realmax_read": ("r=realmax>1e308;", 1.0),
    "end_arith": ("A=[10 20 30]; r=A(end/3+1);", 20.0),
}

# Definite on every path: still compiled, same answer.
COMPILED = {
    "branch_both": ("if 1\n x=5;\nelse\n x=6;\nend\nr=x;", 5.0),
    "elseif_all": ("x0=2; if x0==1\n x=1;\nelseif x0==2\n x=2;\n"
                   "else\n x=3;\nend\nr=x;", 2.0),
    "read_in_branch": ("r=0; if 1\n x=5; r=x;\nend", 5.0),
    "param_read": ("function y=f(a)\n y=a*2;\nend\nr=f(21);", 42.0),
    "accum_loop": ("s=0; for i=1:10\n s=s+i;\nend\nr=s;", 55.0),
    "loop_var_preserved": ("i=99; for i=1:0\n s=1;\nend\nr=i;",
                           99.0),
    # A literal nonempty range assigns the loop variable
    # before any break, so it is definite after the loop.
    "loop_var_after_nonempty":
        ("s=0; for i=1:3\n s=s+i;\nend\nr=i;", 3.0),
    "pi_unassigned": ("r=pi>3.14;", 1.0),
    "pi_assigned": ("pi=3; r=pi;", 3.0),
}


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestDefiniteAssignment(unittest.TestCase):
    def test_unassigned_reads_fall_back_to_interpreter_error(self):
        for name, src in FALLBACK_ERRORS.items():
            with self.subTest(name=name):
                with self.assertRaises(Exception) as interp:
                    run_source(src)
                with self.assertRaises(Exception) as aot:
                    run_aot(src, "r", use_cache=False)
                self.assertEqual(str(aot.exception),
                                 str(interp.exception), name)

    def test_builtin_constants_fall_back_to_interpreter_value(self):
        for name, (src, expected) in FALLBACK_VALUES.items():
            with self.subTest(name=name):
                value, path = run_aot(src, "r", use_cache=False)
                self.assertEqual(path, "interpreter", name)
                self.assertEqual(value, expected, name)

    def test_loop_var_after_empty_range_is_imaginary_unit(self):
        # i was never assigned, so after an empty for it is
        # still the imaginary unit, not the C local's 0.
        value, path = run_aot("for i=1:0\n s=1;\nend\nr=i;", "r",
                              use_cache=False)
        self.assertEqual(path, "interpreter")
        self.assertEqual(value, 1j)

    def test_definite_reads_still_compile(self):
        for name, (src, expected) in COMPILED.items():
            with self.subTest(name=name):
                value, path = run_aot(src, "r", use_cache=False)
                self.assertEqual(path, "compiled", name)
                self.assertAlmostEqual(value, expected, places=9,
                                       msg=name)
                interp = float(run_source(src).env["r"].ravel()[0])
                self.assertAlmostEqual(interp, expected, places=9,
                                       msg=name)

    def test_result_not_definitely_assigned_falls_back(self):
        with self.assertRaises(AotUnsupported):
            transpile("x=1;", "r")
        with self.assertRaises(AotUnsupported):
            transpile("if 0\n r=5;\nend", "r")

    def test_disp_of_maybe_assigned_array_falls_back(self):
        # disp_array prints [] for a NULL buffer; a
        # branch-only array is the interpreter's
        # undefined-variable error, not an empty array.
        src = "if 0\n A=[1 2];\nend\ndisp(A);\nr=1;"
        with self.assertRaises(Exception) as interp:
            run_source(src)
        with self.assertRaises(Exception) as aot:
            run_aot(src, "r", use_cache=False)
        self.assertEqual(str(aot.exception), str(interp.exception))

    def test_standalone_build_rejects_unassigned_read(self):
        # No interpreter behind a standalone binary: the build
        # must fail rather than ship a program reading 0.
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "prog")
            with self.assertRaises(AotUnsupported):
                build_standalone("disp(q);", out)
            self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
