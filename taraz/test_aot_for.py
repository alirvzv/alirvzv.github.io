#!/usr/bin/env python3
"""Guard for Plan-2 step 23: compiled for loops follow MATLAB
semantics, as the interpreter does.

Before the fix a compiled for loop was a C for loop over the
loop variable itself, re-evaluating bound and step each
iteration. Differential probing (12 cases) found 8 divergences:
loop variable one step past the end after the loop, empty range
overwriting it, body modification of the loop variable / bound /
step changing the iteration, continue leaving it one step
further on, a nested loop over the same variable truncating the
outer loop, and 3:0:1 looping forever. The generated code now
evaluates the range once, fixes the count with MathWorks' colon
algorithm (step 31: 0:0.1:0.3 is four iterations ending at
exactly 0.3), and assigns the symmetric colon element each
iteration.
"""
import os
import shutil
import subprocess
import tempfile
import unittest

from aot import build_standalone, run_aot
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")

CASES = {
    "after_loop": ("s=0;\nfor i=1:3\n s=s+i;\nend\nr=i;", 3.0),
    "empty_preserves": ("i=99; s=0;\nfor i=1:0\n s=s+1;\nend\nr=i;",
                        99.0),
    "modify_var": ("s=0;\nfor i=1:5\n s=s+i;\n i=i+10;\nend\nr=s;",
                   15.0),
    "modify_bound": ("n=3; s=0;\nfor i=1:n\n s=s+i;\n n=10;\nend\nr=s;",
                     6.0),
    "modify_step": ("d=1; s=0;\nfor i=1:d:5\n s=s+i;\n d=10;\nend\nr=s;",
                    15.0),
    "step0_asc": ("s=0;\nfor i=1:0:3\n s=s+1;\nend\nr=s;", 0.0),
    "float_colon": ("s=0; c=0;\nfor i=0:0.1:0.3\n s=s+i; c=c+1;\n"
                    "end\nr=c*100+s;", 400.6),
    "break_var": ("s=0;\nfor i=1:10\n if i==4\n break;\n end\n"
                  " s=s+i;\nend\nr=i*100+s;", 406.0),
    "continue_var": ("s=0;\nfor i=1:5\n if i==3\n continue;\n end\n"
                     " s=s+i;\nend\nr=i*100+s;", 512.0),
    "nested_same": ("s=0;\nfor i=1:3\n for i=1:2\n  s=s+1;\n end\n"
                    "end\nr=s*100+i;", 602.0),
    "desc": ("s=0;\nfor i=5:-2:1\n s=s*10+i;\nend\nr=s;", 531.0),
}


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestCompiledForSemantics(unittest.TestCase):
    def test_cases_agree_compiled_and_interpreter(self):
        for name, (src, expected) in CASES.items():
            with self.subTest(name=name):
                value, path = run_aot(src, "r", use_cache=False)
                self.assertEqual(path, "compiled", name)
                self.assertAlmostEqual(value, expected, places=9,
                                       msg=name)
                interp = float(run_source(src).env["r"].ravel()[0])
                self.assertAlmostEqual(interp, expected, places=9,
                                       msg=name)

    def test_descending_zero_step_is_empty_not_infinite(self):
        # Standalone with a timeout: a regression here hangs, and
        # the guard must fail, not hang with it.
        src = ("s=0;\nfor i=3:0:1\n s=s+1;\nend\nr=s;\ndisp(r);")
        with tempfile.TemporaryDirectory() as td:
            prog = os.path.join(td, "prog")
            build_standalone(src, prog)
            out = subprocess.run([prog], capture_output=True,
                                 text=True, timeout=10)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "0")


if __name__ == "__main__":
    unittest.main()
