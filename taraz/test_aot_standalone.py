#!/usr/bin/env python3
"""Guard for the standalone binary (Plan-2 step 21, speed axis
item 4 first half): `taraz build file.m -o prog` compiles the AOT
numeric subset to one native binary that needs no Python at run
time. disp() joined the subset so a built program can show its
result, rendered exactly as the interpreter renders it.

Boundary: a standalone binary has no interpreter to fall back to,
so an unsupported construct fails the build (existing output
untouched) and a runtime shape check prints an error and exits 1
instead of the run_aot fallback code 42.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from aot import AotUnsupported, build_standalone, run_aot
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
HERE = os.path.dirname(os.path.abspath(__file__))


def interpreter_output(src):
    lines = run_source(src).output
    return "\n".join(lines) + "\n" if lines else ""


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestStandaloneBinary(unittest.TestCase):
    def build(self, src, name="prog"):
        tmp = tempfile.mkdtemp(prefix="taraz-standalone-")
        self.addCleanup(shutil.rmtree, tmp, True)
        out = os.path.join(tmp, name)
        build_standalone(src, out)
        return out

    def run_empty_env(self, path):
        # No PATH, no HOME, nothing: the binary must not need
        # Python, Taraz, or any environment to run.
        return subprocess.run([path], capture_output=True, text=True,
                              env={}, timeout=30)

    def check_program(self, src):
        proc = self.run_empty_env(self.build(src))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, interpreter_output(src), src)
        return proc

    def test_loop_function_matrix_program(self):
        self.check_program(
            "function y = sq(x)\n  y = x * x + 1;\nend\n"
            "s = 0;\nfor i = 1:1000\n  s = s + sq(i);\nend\n"
            "disp(s)\n"
            "a = [1 2; 3 4];\nb = a * a;\ndisp(b)\n"
            "disp('done')\n")

    def test_disp_scalar_formatting_matches_interpreter(self):
        # Short format: integral exact, else %.6g, Inf/NaN named,
        # negative zero prints as 0.
        self.check_program(
            "disp(42)\ndisp(1/3)\ndisp(3.14159265358979)\n"
            "disp(1e20)\ndisp(0.00001)\ndisp(-0)\n"
            "disp(1/0)\ndisp(-1/0)\ndisp(0/0)\ndisp(123.456)\n")

    def test_disp_array_and_literals(self):
        self.check_program(
            "a = [1.5 200; 3 4];\ndisp(a)\n"
            "e = zeros(0, 3);\ndisp(e)\n"
            "disp('سلام')\ndisp(\"hi\")\n")

    def test_disp_inside_loop_and_function(self):
        self.check_program(
            "function y = show(x)\n  disp(x)\n  y = x + 1;\nend\n"
            "for i = 1:3\n  disp(show(i))\nend\n")

    def test_run_aot_still_falls_back_and_agrees(self):
        # disp in a run_aot program prints and the result channel
        # still returns the value; unsupported disp forms fall back
        # to the interpreter, which reproduces its own behaviour.
        value, path = run_aot("s = 6 * 7; disp(s)", "s")
        self.assertEqual((value, path), (42.0, "compiled"))
        with self.assertRaises(Exception):
            run_aot("disp()\ns = 1;", "s")

    def test_unsupported_build_leaves_existing_output(self):
        tmp = tempfile.mkdtemp(prefix="taraz-standalone-")
        self.addCleanup(shutil.rmtree, tmp, True)
        out = os.path.join(tmp, "prog")
        with open(out, "w") as fh:
            fh.write("previous build")
        with self.assertRaises(AotUnsupported):
            build_standalone("c = {1, 2};\ndisp(c)", out)
        with open(out) as fh:
            self.assertEqual(fh.read(), "previous build")
        # No build litter beside the output.
        self.assertEqual(os.listdir(tmp), ["prog"])

    def test_user_disp_function_keeps_its_meaning(self):
        # A user function named disp is a user function, not the
        # builtin: the bare call echoes nothing in either path.
        self.check_program(
            "function y = disp(x)\n  y = x * 2;\nend\n"
            "disp(21)\n")
        # An assigned variable named disp is indexed by the
        # interpreter, so disp(...) there falls back / fails build.
        with self.assertRaises(AotUnsupported):
            build_standalone("disp = [10 20];\ndisp(disp(2))",
                             os.path.join(tempfile.mkdtemp(), "p"))

    def test_bare_expression_echo_falls_back(self):
        # Echo semantics stay with the interpreter: build refuses,
        # run_aot falls back and the value still agrees.
        with self.assertRaises(AotUnsupported):
            build_standalone("s = 3;\ns + 1\n",
                             os.path.join(tempfile.mkdtemp(), "p"))
        value, path = run_aot("s = 3;\ns + 1\n", "s")
        self.assertEqual((value, path), (3.0, "interpreter"))

    def test_runtime_shape_error_exits_1_with_message(self):
        # Indexing past the end: the interpreter errors, run_aot
        # falls back to that error, and the standalone binary --
        # with nowhere to fall back to -- reports and exits 1,
        # never the silent fallback code 42.
        src = "a = [1 2];\ndisp(a(5))"
        proc = self.run_empty_env(self.build(src))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("runtime shape error", proc.stderr)
        with self.assertRaises(Exception):
            run_source(src)


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestBuildCli(unittest.TestCase):
    def cli(self, args, cwd):
        return subprocess.run(
            [sys.executable, os.path.join(HERE, "mr.py")] + args,
            capture_output=True, text=True, cwd=cwd, timeout=60)

    def test_build_run_and_default_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "hot.m")
            with open(script, "w") as fh:
                fh.write("s = 0;\nfor i = 1:100\n  s = s + i;\nend\n"
                         "disp(s)\n")
            proc = self.cli(["build", script], tmp)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            built = os.path.join(tmp, "hot")
            self.assertTrue(os.access(built, os.X_OK))
            run = subprocess.run([built], capture_output=True,
                                 text=True, env={}, timeout=30)
            self.assertEqual((run.returncode, run.stdout),
                             (0, "5050\n"))

    def test_build_unsupported_and_usage_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "bad.m")
            with open(script, "w") as fh:
                fh.write("plot([1 2 3])\n")
            proc = self.cli(["build", script, "-o",
                             os.path.join(tmp, "bad")], tmp)
            self.assertEqual(proc.returncode, 1)
            self.assertFalse(os.path.exists(os.path.join(tmp, "bad")))
            self.assertEqual(self.cli(["build"], tmp).returncode, 2)
            self.assertEqual(
                self.cli(["build", script, "--bogus"], tmp).returncode,
                2)
            self.assertEqual(
                self.cli(["build", os.path.join(tmp, "nope.m")],
                         tmp).returncode, 1)


if __name__ == "__main__":
    unittest.main()
