#!/usr/bin/env python3
"""Plan-2 step 17 guard: break/continue with MATLAB semantics.

Witness: the step-16 AOT prototype had to exclude break/continue
because the interpreter raised "undefined variable: break" on the
plainest MATLAB loop. These cases pin the semantics the fix adds:
innermost-loop exit/skip in for (range, matrix, cell) and while,
through if/switch/try, never across a function boundary, an error
outside any loop and directly inside parfor, and agreement between
the interpreter and the AOT-compiled subset.
"""
import shutil
import unittest

from mr import run_source


def val(src, name="s"):
    return float(run_source(src).env[name].ravel()[0])


class TestBreakContinue(unittest.TestCase):
    def test_for_break(self):
        src = ("s=0; for i=1:10\n if i>3\n  break\n end\n"
               " s=s+i;\nend\n")
        self.assertEqual(val(src), 6)
        self.assertEqual(val(src, "i"), 4)

    def test_for_continue(self):
        src = ("s=0; for i=1:5\n if i==3\n  continue\n end\n"
               " s=s+i;\nend\n")
        self.assertEqual(val(src), 12)

    def test_while_break_continue(self):
        src = ("s=0; i=0;\nwhile true\n i=i+1;\n"
               " if i==3\n  continue\n end\n"
               " if i>5\n  break\n end\n s=s+i;\nend\n")
        self.assertEqual(val(src), 1 + 2 + 4 + 5)

    def test_nested_break_is_innermost(self):
        src = ("s=0; for i=1:3\n for j=1:10\n"
               "  if j>2\n   break\n  end\n  s=s+1;\n end\nend\n")
        self.assertEqual(val(src), 6)

    def test_break_through_switch_breaks_loop(self):
        src = ("s=0; for i=1:10\n switch i\n  case 3\n   break\n"
               "  otherwise\n   s=s+i;\n end\nend\n")
        self.assertEqual(val(src), 1 + 2)

    def test_break_continue_through_try(self):
        src = ("s=0; for i=1:10\n try\n"
               "  if i==2\n   continue\n  end\n"
               "  if i>4\n   break\n  end\n  s=s+i;\n"
               " catch\n  s=-999;\n end\nend\n")
        self.assertEqual(val(src), 1 + 3 + 4)

    def test_for_over_matrix_and_cell(self):
        self.assertEqual(
            val("s=0; for v=[10 20 30 40]\n if v>20\n  break\n"
                " end\n s=s+v;\nend\n"), 30)
        self.assertEqual(
            val("s=0; for c={1,2,3,4}\n if c{1}==3\n  continue\n"
                " end\n s=s+c{1};\nend\n"), 1 + 2 + 4)

    def test_function_loop_break(self):
        src = ("function y=f(n)\n y=0;\n for i=1:n\n"
               "  if i>3\n   break\n  end\n  y=y+i;\n end\nend\n"
               "s=f(10);\n")
        self.assertEqual(val(src), 6)

    def test_break_outside_loop_errors(self):
        for src in ("break\n", "continue\n",
                    "if true\n break\nend\n"):
            with self.assertRaises(Exception) as cm:
                run_source(src)
            self.assertIn("فقط درون حلقه", str(cm.exception), src)

    def test_break_never_crosses_function_boundary(self):
        src = ("function y=g()\n break\n y=1;\nend\n"
               "s=0; for i=1:3\n s=s+g();\nend\n")
        with self.assertRaises(Exception) as cm:
            run_source(src)
        self.assertIn("فقط درون حلقه", str(cm.exception))

    def test_parfor_rejects_direct_break(self):
        src = ("s=0;\nparfor i=1:3\n if i>1\n  break\n end\n"
               " s=s+i;\nend\n")
        with self.assertRaises(Exception) as cm:
            run_source(src)
        self.assertIn("parfor", str(cm.exception))

    def test_parfor_inner_for_break_ok(self):
        src = ("a=zeros(1,3);\nparfor i=1:3\n t=0;\n"
               " for j=1:10\n  if j>i\n   break\n  end\n"
               "  t=t+j;\n end\n a(i)=t;\nend\ns=sum(a);\n")
        self.assertEqual(val(src), 1 + 3 + 6)

    def test_break_is_reserved(self):
        with self.assertRaises(Exception):
            run_source("break=3;\n")


CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestAotAgreement(unittest.TestCase):
    def test_compiled_break_continue_match_interpreter(self):
        from aot import run_aot
        cases = [
            ("s=0; for i=1:100000\n if i>100\n  break\n end\n"
             " s=s+i;\nend\n", 100 * 101 / 2),
            ("s=0; for i=1:1000\n if mod(i,2)==0\n  continue\n"
             " end\n s=s+i;\nend\n", 500 * 500),
            ("s=0; i=0;\nwhile i<100000\n i=i+1;\n"
             " if i>50\n  break\n end\n s=s+i;\nend\n",
             50 * 51 / 2),
        ]
        for src, expected in cases:
            value, path = run_aot(src, "s")
            self.assertEqual(path, "compiled", src)
            self.assertEqual(value, expected, src)
            self.assertEqual(value, val(src), src)

    def test_break_outside_loop_falls_back_and_errors(self):
        from aot import run_aot
        with self.assertRaises(Exception) as cm:
            run_aot("s=1;\nbreak\n", "s")
        self.assertIn("فقط درون حلقه", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
