#!/usr/bin/env python3
"""Phase 271 tests: quadgk. Closed-form expected values."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# int_0^inf exp(-x^2) dx = sqrt(pi)/2.
src = "[q, err] = quadgk(@(x) exp(-x.^2), 0, inf); "
assert abs(num(src + "x = q;") - math.sqrt(math.pi) / 2) < 1e-9
assert 0 <= num(src + "x = err;") < 1e-7
# int_0^pi sin(x) dx = 2; reversed limits flip the sign.
assert abs(num("[q, err] = quadgk(@(x) sin(x), 0, pi); x = q;") - 2) < 1e-10
assert abs(num("q = quadgk(@(x) sin(x), pi, 0); x = q;") + 2) < 1e-10
# int_-1^1 |x| dx = 1, kink declared as a waypoint.
assert abs(num("q = quadgk(@(x) abs(x), -1, 1, 'Waypoints', 0); "
               "x = q;") - 1) < 1e-10
# int_0^1 log(x) dx = -1 (endpoint singularity).
assert abs(num("q = quadgk(@(x) log(x), 0, 1); x = q;") + 1) < 1e-8
# Complex integrand: int_0^1 exp(i x) dx = sin(1) + i(1-cos(1)).
q = val("q = quadgk(@(x) exp(1i*x), 0, 1); x = q;", "x")[0, 0]
assert abs(q - complex(math.sin(1), 1 - math.cos(1))) < 1e-9
# Equal limits give exactly zero.
assert num("[q, err] = quadgk(@(x) x, 2, 2); x = q + err;") == 0.0
# Tight tolerance on a peaked integrand: int_0^1 1/(1+100(x-.3)^2)
# = (atan(7)+atan(3))/10.
want = (math.atan(7) + math.atan(3)) / 10
got = num("q = quadgk(@(x) 1./(1+100*(x-0.3).^2), 0, 1, "
          "'AbsTol', 1e-12, 'RelTol', 1e-12); x = q;")
assert abs(got - want) < 1e-10
expect_error("q = quadgk(@(x) x, 0, 1, 'AbsTol', -1);")
expect_error("q = quadgk(@(x) x, 0, 1, 'Waypoints', 2);")
expect_error("q = quadgk(@(x) [x x], 0, 1);")
expect_error("q = quadgk(@(x) x, nan, 1);")
print("phase 271 quadgk: all tests passed")
