#!/usr/bin/env python3
"""Guard for 2-D arrays and small matrix operations in the AOT
subset (Plan-2 step 20, speed axis item 2 remainder).

Compiled results must agree with the interpreter and closed forms;
runtime shape failures must fall back to the interpreter, which
reproduces the exact behaviour or error; nested matrix
expressions stay outside the subset.
"""
import math
import shutil
import unittest

from aot import AotUnsupported, run_aot, transpile
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestAotMatrixCompiled(unittest.TestCase):
    def check(self, src, expected, var="s"):
        value, path = run_aot(src, var)
        self.assertEqual(path, "compiled", src)
        self.assertTrue(math.isclose(value, expected, rel_tol=1e-9),
                        f"{value} != {expected}: {src}")
        interp = float(run_source(src).env[var].ravel()[0])
        self.assertTrue(math.isclose(value, interp, rel_tol=1e-9), src)

    def test_construct_and_index(self):
        self.check("a=zeros(3,4); a(2,3)=5; s=a(2,3)+a(8);", 10.0)
        self.check("a=ones(2,3); b=eye(3); c=a*b; s=sum(c);", 6.0)
        self.check("a=eye(2,3); s=a(2,2)+a(1,3);", 1.0)

    def test_literal_column_major(self):
        # a(3) is a(1,2) in column-major linear indexing.
        self.check("a=[1 2;3 4]; s=a(3)*10+a(2,1);", 23.0)
        self.check("a=[1 2;3 4]; a=[a(2,2) 0;0 a(1,1)];"
                   " s=a(1,1)*10+a(2,2);", 41.0)

    def test_matmul_and_transpose(self):
        self.check("a=[1 2;3 4]; b=a*a; s=b(2,2);", 22.0)
        self.check("a=[1 2;3 4]; a=a*a; s=a(1,2);", 10.0)
        self.check("a=[1 2;3 4]; b=a'; s=b(1,2)*10+b(2,1);", 32.0)
        self.check("a=[1 2 3;4 5 6]; b=a.'; s=b(3,2);", 6.0)

    def test_elementwise_and_scaling(self):
        self.check(
            "a=[1 2;3 4]; b=a+a; c=b-a; d=a.*a; e=a./2; f=2*a;"
            " g=a.^2; h=2.^a; i=-a; j=10-a;"
            " s=sum(b)+sum(c)+sum(d)+sum(e)+sum(f)+sum(g)+sum(h)"
            "+sum(i)+sum(j);",
            20 + 10 + 30 + 5 + 20 + 30 + 30 - 10 + 30)

    def test_copy_is_value_not_alias(self):
        self.check("a=[1 2;3 4]; b=a; b(1,1)=99;"
                   " s=a(1,1)*1000+b(1,1);", 1099.0)

    def test_sum_forms(self):
        # sum(A) without a dimension is the total (COMPAT D01).
        self.check("a=[1 2;3 4]; s=sum(a)+sum(a,'all')+sum(sum(a));",
                   30.0)
        self.check("a=[1 2;3 4]; b=sum(a,1); s=b(1)*10+b(2);", 46.0)
        self.check("a=[1 2;3 4]; b=sum(a,2); s=b(1)*10+b(2);", 37.0)

    def test_shape_queries(self):
        self.check("a=[1 2;3 4]; s=length(a)+numel(a)+size(a,1)"
                   "+size(a,2)+size(a,3)+trace(a);", 2 + 4 + 2 + 2 + 1 + 5)
        self.check("a=zeros(2,5); b=size(a); s=b(1)*10+b(2);", 25.0)
        self.check("a=zeros(0,3); s=length(a)+numel(a);", 0.0)

    def test_resize_and_captured_dimensions(self):
        self.check("n=3; a=zeros(n,n); n=5; s=length(a);", 3.0)
        self.check("a=zeros(2,2); a=zeros(3,1); a(3)=7;"
                   " s=sum(a)+length(a);", 10.0)
        self.check("a=zeros(1,4); for i=1:4\n a(i)=i*i;\nend\n"
                   "s=sum(a);", 30.0)

    def test_stencil_grid(self):
        # 2-D diffusion sweep: the hot nested-loop shape of IE and
        # numeric coursework, checked against the interpreter.
        src = ("n=20; a=zeros(n,n); b=zeros(n,n);"
               " for i=1:n\n for j=1:n\n a(i,j)=i*j;\n end\n end\n"
               "for t=1:10\n"
               " for i=2:n-1\n for j=2:n-1\n"
               "  b(i,j)=0.25*(a(i-1,j)+a(i+1,j)+a(i,j-1)+a(i,j+1));\n"
               " end\n end\n a=b;\nend\ns=sum(a);\n")
        value, path = run_aot(src, "s")
        self.assertEqual(path, "compiled")
        interp = float(run_source(src).env["s"].ravel()[0])
        self.assertTrue(math.isclose(value, interp, rel_tol=1e-9))

    def test_small_matmul_loop(self):
        src = ("a=zeros(8,8); b=zeros(8,8);"
               " for i=1:8\n for j=1:8\n a(i,j)=i+j; b(i,j)=i-j;\n"
               " end\n end\n"
               "s=0; for k=1:5000\n c=a*b; s=s+c(1,1);\nend\n")
        # c(1,1) = sum_j (1+j)(j-1) = sum_j (j^2-1), j=1..8 = 196.
        self.check(src, 5000 * sum(j * j - 1 for j in range(1, 9)))

    def test_function_local_matrix(self):
        self.check("function y=f(x)\n a=[x 2;3 4]; b=a*a; y=b(1,1);\n"
                   "end\ns=f(5);", 31.0)


class TestAotMatrixFallback(unittest.TestCase):
    def test_growth_assignment_falls_back(self):
        value, path = run_aot("a=[1 2;3 4]; a(3,3)=9; s=a(3,3);", "s")
        self.assertEqual((value, path), (9.0, "interpreter"))

    def test_dimension_mismatch_raises_interpreter_error(self):
        with self.assertRaises(Exception):
            run_aot("a=[1 2;3 4]; b=a+ones(3,3); s=1;", "s")
        with self.assertRaises(Exception):
            run_aot("a=[1 2;3 4]; b=a*ones(3,3); s=1;", "s")

    def test_bad_index_raises_interpreter_error(self):
        with self.assertRaises(Exception):
            run_aot("a=[1 2;3 4]; s=a(5,1);", "s")
        with self.assertRaises(Exception):
            run_aot("a=[1 2;3 4]; a(1.5,1)=3; s=1;", "s")
        with self.assertRaises(Exception):
            run_aot("a=zeros(-1,2); s=1;", "s")

    def test_nested_matrix_expression_unsupported(self):
        with self.assertRaises(AotUnsupported):
            transpile("a=[1 2;3 4]; b=(a+a)*a; s=b(1,1);", "s")
        with self.assertRaises(AotUnsupported):
            transpile("a=zeros(2,2,2); s=1;", "s")
        with self.assertRaises(AotUnsupported):
            transpile("a=[1 2;3]; s=1;", "s")


if __name__ == "__main__":
    unittest.main()
