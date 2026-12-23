#!/usr/bin/env python3
"""Guard for user scalar functions in the AOT subset (Plan-2 step 19).

Before this step a user-function call raised AotUnsupported
("statement function") and the whole program ran interpreted
(20k-call loop: 588.9 ms median). Now a single-output top-level
function compiles, but only where the interpreter's semantics are
preserved exactly: no hoisting in the script, every definition
visible inside bodies (recursion, mutual recursion), output
definitely assigned on every path and at every return, and any
shadowing that would turn a call into indexing falls back so the
interpreter produces its own answer or error.
"""
import math
import shutil
import unittest

from aot import AotUnsupported, run_aot, transpile
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestCompiledUserFunctions(unittest.TestCase):
    def check(self, src, expected):
        value, path = run_aot(src, "s")
        self.assertEqual(path, "compiled")
        self.assertTrue(math.isclose(value, expected, rel_tol=1e-9),
                        f"{value} != {expected}")
        interp = float(run_source(src).env["s"].ravel()[0])
        self.assertTrue(math.isclose(value, interp, rel_tol=1e-9))

    def test_call_in_loop_closed_form(self):
        self.check("function y=sq(x)\n y=x*x+1;\nend\ns=0;\n"
                   "for i=1:20000\n s=s+sq(i);\nend\n",
                   20000 * 20001 * 40001 / 6 + 20000)

    def test_recursion(self):
        self.check("function y=fact(n)\n if n<=1\n  y=1;\n else\n"
                   "  y=n*fact(n-1);\n end\nend\ns=fact(10);\n",
                   3628800.0)

    def test_mutual_recursion_forward_reference_in_body(self):
        self.check("function y=f(x)\n y=g(x)+1;\nend\n"
                   "function y=g(x)\n y=x*2;\nend\ns=f(3);\n", 7.0)

    def test_early_return_and_break_inside(self):
        self.check("function y=f(n)\n y=0;\n for i=1:n\n"
                   "  if i>4\n   break;\n  end\n  y=y+i;\n end\n"
                   " return;\n y=999;\nend\ns=f(100);\n", 10.0)

    def test_local_array_and_two_params(self):
        self.check("function y=f(n,k)\n a=zeros(1,n);\n"
                   " for i=1:n\n  a(i)=i*k;\n end\n y=sum(a);\nend\n"
                   "s=f(100,3);\n", 3 * 100 * 101 / 2)

    def test_user_function_shadows_builtin_after_definition(self):
        self.check("function y=sqrt(x)\n y=x+100;\nend\ns=sqrt(4);\n",
                   104.0)
        # Before the definition the builtin still answers, as in
        # the interpreter (no hoisting).
        self.check("s=sqrt(4);\nfunction y=sqrt(x)\n y=x+100;\nend\n",
                   2.0)

    def test_unused_multi_output_definition_ignored(self):
        self.check("function [a,b]=f(x)\n a=x; b=x+1;\nend\ns=7;\n", 7.0)

    def test_c_keyword_and_pi_shadowing_variables(self):
        self.check("int=5;\ndouble=2;\ns=int+double;\n", 7.0)
        self.check("pi=3;\ns=pi;\n", 3.0)

    def test_expression_statement_discards_output(self):
        self.check("function y=f(x)\n y=x;\nend\nf(3);\ns=1;\n", 1.0)


class TestFallbackPreservesInterpreter(unittest.TestCase):
    def test_call_before_definition_errors_in_interpreter(self):
        with self.assertRaises(AotUnsupported):
            transpile("s=sq(3);\nfunction y=sq(x)\n y=x*x;\nend\n", "s")
        with self.assertRaises(Exception):
            run_aot("s=sq(3);\nfunction y=sq(x)\n y=x*x;\nend\n", "s")

    def test_conditionally_unassigned_output_falls_back(self):
        src = ("function y=f(x)\n if x>0\n  y=1;\n end\nend\ns=f(-1);\n")
        with self.assertRaises(AotUnsupported):
            transpile(src, "s")
        with self.assertRaises(Exception):  # interpreter's own error
            run_aot(src, "s")

    def test_return_before_output_assigned_falls_back(self):
        src = ("function y=f(x)\n if x>0\n  return;\n end\n y=2;\nend\n"
               "s=f(1);\n")
        with self.assertRaises(AotUnsupported):
            transpile(src, "s")

    def test_multi_output_call_falls_back(self):
        src = "function [a,b]=f(x)\n a=x; b=x+1;\nend\ns=f(3);\n"
        value, path = run_aot(src, "s")
        self.assertEqual((value, path), (3.0, "interpreter"))

    def test_wrong_arity_falls_back_to_interpreter_error(self):
        src = "function y=f(x)\n y=x;\nend\ns=f(1,2);\n"
        with self.assertRaises(AotUnsupported):
            transpile(src, "s")
        with self.assertRaises(Exception):
            run_aot(src, "s")

    def test_assign_then_call_falls_back(self):
        # f=5 makes f(3) indexing in the interpreter, not a call.
        src = "function y=f(x)\n y=x*2;\nend\nf=5;\ns=f(3);\n"
        with self.assertRaises(AotUnsupported):
            transpile(src, "s")
        with self.assertRaises(Exception):
            run_aot(src, "s")

    def test_duplicate_definition_falls_back(self):
        src = ("function y=f(x)\n y=x;\nend\n"
               "function y=f(x)\n y=x+1;\nend\ns=f(3);\n")
        with self.assertRaises(AotUnsupported):
            transpile(src, "s")

    def test_nested_definition_falls_back(self):
        src = ("function y=f(x)\n function z=g(w)\n  z=w+1;\n end\n"
               " y=g(x);\nend\ns=f(3);\n")
        with self.assertRaises(AotUnsupported):
            transpile(src, "s")


if __name__ == "__main__":
    unittest.main()
