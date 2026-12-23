#!/usr/bin/env python3
"""Guard for Plan-2 step 26: one recursion limit, both paths.

MathWorks documents MATLAB's default RecursionLimit as 500.
Differential probing found neither Taraz path honoured it:

* The interpreter's own check said 500, but Python's default
  recursion limit (1000 frames, ~16 per Taraz call) killed a
  plain countdown recursion at depth 58 with a generic
  depth error -- a script MATLAB runs to 500 failed here.
* The compiled binary had no limit at all: f(2000) returned
  2000 compiled against the interpreter's error, silently
  changing behaviour, which the AOT boundary forbids.

The interpreter now raises Python's limit enough for its own
500 to be the binding one (run_source and the REPL), and the
generated C counts user-function call depth: at 500 it exits
with the fallback code so run_aot reproduces the interpreter's
exact error, and a standalone binary reports the limit and
exits 1. The limit is call depth, not self-recursion: mutual
recursion and a 501-deep chain of distinct functions hit it
too, and depth is released on every return path, so sequential
deep calls each get the full budget.
"""
import contextlib
import io
import os
import shutil
import subprocess
import tempfile
import unittest

from aot import build_standalone, run_aot
from mr import ReplSession, run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")

COUNTDOWN = (
    "function y=f(n)\n"
    " if n<=0\n  y=0;\n else\n  y=f(n-1)+1;\n end\n"
    "end\n")
MUTUAL = (
    "function y=f(n)\n"
    " if n<=0\n  y=0;\n else\n  y=g(n-1)+1;\n end\n"
    "end\n"
    "function y=g(n)\n"
    " if n<=0\n  y=0;\n else\n  y=f(n-1)+1;\n end\n"
    "end\n")
EARLY_RETURN = (
    "function y=f(n)\n"
    " if n<=0\n  y=0;\n  return;\n end\n"
    " y=f(n-1)+1;\n"
    "end\n")
DISP_COUNTDOWN = (
    "function y=f(n)\n"
    " disp(n);\n"
    " if n<=0\n  y=0;\n else\n  y=f(n-1)+1;\n end\n"
    "end\n")


def chain(depth):
    """depth distinct functions, each calling the next."""
    parts = []
    for i in range(depth):
        if i + 1 < depth:
            parts.append(
                f"function y=f{i}(n)\n y=f{i + 1}(n)+1;\nend\n")
        else:
            parts.append(f"function y=f{i}(n)\n y=n;\nend\n")
    return "".join(parts) + "r=f0(0);"


class TestInterpreterLimit(unittest.TestCase):
    def test_countdown_reaches_500_calls(self):
        # f(499) nests f(499)..f(0): exactly 500 calls.
        interp = run_source(COUNTDOWN + "r=f(499);")
        self.assertEqual(float(interp.env["r"].ravel()[0]), 499.0)

    def test_501st_call_is_the_recursion_error(self):
        with self.assertRaises(Exception) as ctx:
            run_source(COUNTDOWN + "r=f(500);")
        self.assertIn("recursion", str(ctx.exception))

    def test_repl_reaches_the_same_limit(self):
        session = ReplSession()
        for line in COUNTDOWN.splitlines():
            session.feed(line)
        out = session.feed("disp(f(499));")
        self.assertIn("499", "\n".join(out))


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestCompiledLimit(unittest.TestCase):
    def test_compiled_countdown_at_the_limit(self):
        value, path = run_aot(COUNTDOWN + "r=f(499);", "r",
                              use_cache=False)
        self.assertEqual((value, path), (499.0, "compiled"))

    def test_past_the_limit_falls_back_to_the_same_error(self):
        for name, src in (
                ("countdown", COUNTDOWN + "r=f(500);"),
                ("countdown2000", COUNTDOWN + "r=f(2000);"),
                ("mutual", MUTUAL + "r=f(500);"),
                ("chain501", chain(501))):
            with self.subTest(name=name):
                with self.assertRaises(Exception) as interp:
                    run_source(src)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    with self.assertRaises(Exception) as aot:
                        run_aot(src, "r", use_cache=False)
                self.assertEqual(str(aot.exception),
                                 str(interp.exception), name)
                # The binary's partial disp output is discarded
                # on fallback; the interpreter rerun decides.
                self.assertEqual(buf.getvalue(), "", name)

    def test_mutual_recursion_at_the_limit_compiles(self):
        value, path = run_aot(MUTUAL + "r=f(499);", "r",
                              use_cache=False)
        self.assertEqual((value, path), (499.0, "compiled"))

    def test_depth_is_released_on_every_return(self):
        # Early return and fallthrough alike: two sequential
        # 500-deep calls each get the full budget.
        for name, src in (
                ("early", EARLY_RETURN + "r=f(499)+f(499);"),
                ("fallthrough", COUNTDOWN + "r=f(499)+f(499);")):
            with self.subTest(name=name):
                value, path = run_aot(src, "r", use_cache=False)
                self.assertEqual((value, path), (998.0, "compiled"))

    def test_standalone_reports_the_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            prog = os.path.join(tmp, "prog")
            build_standalone(COUNTDOWN + "disp(f(499));", prog)
            ok = subprocess.run([prog], capture_output=True,
                                text=True)
            self.assertEqual(ok.returncode, 0)
            self.assertEqual(ok.stdout, "499\n")

            build_standalone(DISP_COUNTDOWN + "disp(f(500));", prog)
            deep = subprocess.run([prog], capture_output=True,
                                  text=True)
            self.assertEqual(deep.returncode, 1)
            self.assertIn("recursion limit of 500", deep.stderr)
            # disp inside f printed 500..1 before the 501st
            # call was refused; no result line follows.
            lines = deep.stdout.splitlines()
            self.assertEqual(len(lines), 500)
            self.assertEqual((lines[0], lines[-1]), ("500", "1"))


if __name__ == "__main__":
    unittest.main()
