#!/usr/bin/env python3
"""Guard for Plan-2 step 22: scalar-math agreement between the
compiled AOT subset, the interpreter, and MATLAB's official
mod/rem/round conventions (MathWorks reference pages).

Before the fix, differential probing found the compiled path
silently changing behaviour: mod/rem had the wrong sign
(fmod/remainder are neither MATLAB function), sign(NaN) was 0,
round was banker's in the interpreter, and sqrt/log/asin of a
negative-domain value returned NaN instead of MATLAB's complex
result. The boundary rule is that compilation never changes
behaviour, so complex-domain operations fall back.
"""
import math
import os
import shutil
import subprocess
import tempfile
import unittest

from aot import build_standalone, run_aot
from mr import run_source

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def interp_value(src, var="r"):
    return run_source(src).env[var].ravel()[0]


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestCompiledScalarMath(unittest.TestCase):
    def check_compiled(self, expr, expected):
        src = f"r = {expr};"
        value, path = run_aot(src, "r", use_cache=False)
        self.assertEqual(path, "compiled", expr)
        if math.isnan(expected):
            self.assertTrue(math.isnan(value), expr)
        else:
            self.assertTrue(math.isclose(value, expected, rel_tol=1e-12),
                            f"{expr}: {value} != {expected}")
        self.assertTrue(
            math.isclose(float(interp_value(src)), value, rel_tol=1e-12)
            or (math.isnan(value)
                and math.isnan(float(interp_value(src)))), expr)

    def test_mod_takes_divisor_sign(self):
        self.check_compiled("mod(-3, 2)", 1.0)
        self.check_compiled("mod(3, -2)", -1.0)
        self.check_compiled("mod(17, 5)", 2.0)
        self.check_compiled("mod(-17, 5)", 3.0)

    def test_mod_by_zero_is_dividend(self):
        # MathWorks: mod(a, 0) returns a.
        self.check_compiled("mod(5, 0)", 5.0)
        self.check_compiled("mod(-5, 0)", -5.0)

    def test_rem_takes_dividend_sign(self):
        self.check_compiled("rem(-3, 2)", -1.0)
        self.check_compiled("rem(3, -2)", 1.0)
        self.check_compiled("rem(5, 3)", 2.0)
        self.check_compiled("rem(-5, 3)", -2.0)

    def test_rem_by_zero_is_nan(self):
        # MathWorks: rem(a, 0) returns NaN.
        self.check_compiled("rem(5, 0)", math.nan)

    def test_sign_nan_is_nan(self):
        self.check_compiled("sign(0/0)", math.nan)
        self.check_compiled("sign(-7)", -1.0)
        self.check_compiled("sign(0)", 0.0)

    def test_round_halfway_away_from_zero(self):
        self.check_compiled("round(2.5)", 3.0)
        self.check_compiled("round(-2.5)", -3.0)
        self.check_compiled("round(3.5)", 4.0)
        self.check_compiled("round(-3.5)", -4.0)

    def test_real_domain_still_compiles(self):
        self.check_compiled("sqrt(4)", 2.0)
        self.check_compiled("log(exp(2))", 2.0)
        self.check_compiled("asin(1)", math.pi / 2)
        self.check_compiled("(-2)^3", -8.0)
        self.check_compiled("(-2)^2", 4.0)
        self.check_compiled("0^(-1)", math.inf)


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestComplexDomainFallsBack(unittest.TestCase):
    def check_fallback_complex(self, expr):
        src = f"r = {expr};"
        value, path = run_aot(src, "r", use_cache=False)
        self.assertEqual(path, "interpreter", expr)
        expected = complex(interp_value(src))
        self.assertTrue(abs(value - expected) < 1e-12,
                        f"{expr}: {value} != {expected}")
        self.assertNotEqual(expected.imag, 0.0, expr)

    def test_sqrt_negative(self):
        self.check_fallback_complex("sqrt(-1)")

    def test_log_negative(self):
        self.check_fallback_complex("log(-1)")
        self.check_fallback_complex("log10(-100)")

    def test_inverse_trig_outside_unit(self):
        self.check_fallback_complex("asin(2)")
        self.check_fallback_complex("acos(2)")

    def test_negative_base_fractional_power(self):
        self.check_fallback_complex("(-8)^(1/3)")

    def test_elementwise_power_domain(self):
        src = "a = [-8 4]; b = a.^(1/3); r = sum(b);"
        value, path = run_aot(src, "r", use_cache=False)
        self.assertEqual(path, "interpreter")
        self.assertTrue(abs(value - complex(interp_value(src))) < 1e-12)

    def test_domain_in_loop_falls_back(self):
        src = ("s = 0; for i = 1:5\n s = s + sqrt(i - 3);\nend\nr = s;")
        value, path = run_aot(src, "r", use_cache=False)
        self.assertEqual(path, "interpreter")
        self.assertTrue(abs(value - complex(interp_value(src))) < 1e-12)

    def test_power_is_not_compiled(self):
        # power() became an interpreter builtin in step 40, but
        # it is still outside the compiled subset: it falls back
        # and the interpreter's complex result stands, never a
        # compiled NaN.
        src = "r = power(-2, 0.5);"
        value, path = run_aot(src, "r", use_cache=False)
        self.assertEqual(path, "interpreter")
        self.assertTrue(abs(value - complex(interp_value(src))) < 1e-12)


class TestInterpreterConventions(unittest.TestCase):
    def test_round_with_digits(self):
        self.assertEqual(float(interp_value("r = round(123.456, 2);")),
                         123.46)
        self.assertEqual(float(interp_value("r = round(123.456, -1);")),
                         120.0)
        self.assertEqual(float(interp_value("r = round(1.25, 1);")), 1.3)
        self.assertEqual(float(interp_value("r = round(-1.25, 1);")), -1.3)

    def test_round_array_and_complex(self):
        out = run_source("r = round([2.5 -2.5 3.5]);").env["r"]
        self.assertEqual(out.ravel().tolist(), [3.0, -3.0, 4.0])
        self.assertEqual(complex(interp_value("r = round(2.5 + 3.5i);")),
                         3 + 4j)

    def test_mod_by_zero_array(self):
        out = run_source("r = mod([5 -5], 0);").env["r"]
        self.assertEqual(out.ravel().tolist(), [5.0, -5.0])


@unittest.skipUnless(CC, "no C compiler on this machine")
class TestStandaloneDomain(unittest.TestCase):
    def test_standalone_complex_domain_errors_not_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            prog = os.path.join(tmp, "prog")
            build_standalone("x = sqrt(-1); disp(x);", prog)
            proc = subprocess.run([prog], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            self.assertIn("complex result", proc.stderr)
            self.assertNotIn("NaN", proc.stdout)


if __name__ == "__main__":
    unittest.main()
