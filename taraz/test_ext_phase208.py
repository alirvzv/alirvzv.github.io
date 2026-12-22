#!/usr/bin/env python3
"""Phase 208 tests: integral2d/gauss2d, exact hand values."""
import math

from mr import EvalError, run_source


def val(src, var):
    return run_source(src).env[var]


# int_0^1 int_0^1 x*y dy dx = 1/4.
src = "[q, err] = integral2d(@(x, y) x.*y, 0, 1, 0, 1);"
assert abs(val(src, "q")[0, 0] - 0.25) < 1e-10
assert val(src, "err")[0, 0] < 1e-8
# int (x^2 + y^2) over the unit square = 2/3.
q = val("q = integral2d(@(x, y) x.^2 + y.^2, 0, 1, 0, 1);", "q")
assert abs(q[0, 0] - 2 / 3) < 1e-10
# Triangle 0 <= y <= x <= 1 has area 1/2 (non-rectangular limit).
q = val("q = integral2d(@(x, y) x.*0 + 1, 0, 1, 0, @(x) x);", "q")
assert abs(q[0, 0] - 0.5) < 1e-10
# int_0^pi int_0^1 sin(x) dy dx = 2.
q = val("q = integral2d(@(x, y) sin(x), 0, pi, 0, 1);", "q")
assert abs(q[0, 0] - 2) < 1e-9
# Reversed x limits flip the sign.
q = val("q = integral2d(@(x, y) x.*y, 1, 0, 0, 1);", "q")
assert abs(q[0, 0] + 0.25) < 1e-10
# Degenerate x range integrates to zero.
q = val("q = integral2d(@(x, y) x.*y, 1, 1, 0, 1);", "q")
assert q[0, 0] == 0

# Gauss-Legendre n=2 is exact up to degree 3 per variable:
# int x^3 y^3 over the unit square = 1/16.
q = val("q = gauss2d(@(x, y) x.^3 .* y.^3, 0, 1, 0, 1, 2);", "q")
assert abs(q[0, 0] - 1 / 16) < 1e-12
# n=5 on exp(x+y): (e-1)^2 to near machine precision.
q = val("q = gauss2d(@(x, y) exp(x + y), 0, 1, 0, 1, 5);", "q")
assert abs(q[0, 0] - (math.e - 1) ** 2) < 1e-9

for bad in ("integral2d(@(x, y) x.*y, 0, inf, 0, 1);",
            "integral2d(@(x, y) x.*y, 0, 1, 0, 1, 'AbsTol', -1);",
            "integral2d(@(x, y) [x y], 0, 1, 0, 1);",
            "gauss2d(@(x, y) x.*y, 0, 1, 0, 1, 0);"):
    try:
        run_source(bad)
        raise AssertionError(f"expected EvalError: {bad}")
    except EvalError:
        pass

print("test_ext_phase208: all passed")
