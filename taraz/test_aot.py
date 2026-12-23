#!/usr/bin/env python3
"""Guard for the AOT prototype boundary (Plan-2 step 16).

Compiled subset must agree with the interpreter and closed forms;
outside the subset must fall back to the interpreter, never guess.
"""
import math
import shutil
import unittest

from aot import AotUnsupported, run_aot, transpile
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestAotCompiled(unittest.TestCase):
    def check(self, src, var, expected):
        value, path = run_aot(src, var)
        self.assertEqual(path, "compiled")
        self.assertTrue(math.isclose(value, expected, rel_tol=1e-9),
                        f"{value} != {expected}")
        interp = float(run_source(src).env[var].ravel()[0])
        self.assertTrue(math.isclose(value, interp, rel_tol=1e-9))

    def test_scalar_loop(self):
        self.check("s=0; for i=1:100000\n s=s+i;\nend\n", "s",
                   100000 * 100001 / 2)

    def test_indexed_assign(self):
        self.check("a=zeros(1,20000); for i=1:20000\n a(i)=i*i;\nend\n"
                   "s=sum(a);\n", "s", 20000 * 20001 * 40001 / 6)

    def test_eoq_sqrt_loop(self):
        self.check("s=0; for d=1000:10999\n s=s+sqrt(2*d*50/2);\nend\n",
                   "s", sum(math.sqrt(2 * d * 50 / 2)
                            for d in range(1000, 11000)))

    def test_step_and_negative_step(self):
        self.check("s=0; for i=1:2:99\n s=s+i;\nend\n", "s",
                   sum(range(1, 100, 2)))
        self.check("s=0; for i=10:-3:1\n s=s+i;\nend\n", "s",
                   sum(range(10, 0, -3)))

    def test_if_while(self):
        self.check("s=0; i=0;\nwhile i<100\n i=i+1;\n"
                   " if i<=5\n  s=s+i;\n else\n  s=s+1;\n end\nend\n", "s",
                   sum(range(1, 6)) + 95)


class TestAotFallback(unittest.TestCase):
    def test_cell_falls_back(self):
        value, path = run_aot("c={1,2}; s=3;", "s")
        self.assertEqual((value, path), (3.0, "interpreter"))

    def test_unknown_call_named(self):
        with self.assertRaises(AotUnsupported):
            transpile("s=eoq(1000,50,2);", "s")

    def test_3d_zeros_named(self):
        # 2-D zeros compile since step 20; 3-D stays outside.
        with self.assertRaises(AotUnsupported):
            transpile("a=zeros(3,3,3); s=1;", "s")


if __name__ == "__main__":
    unittest.main()
