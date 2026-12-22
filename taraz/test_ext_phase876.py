#!/usr/bin/env python3
"""Phase 876 tests: exprjit.  Hand values for 2x+1 and x^2+y;
the second identical source must be a cache hit; anything
outside the whitelist is rejected before compilation."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["Y"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


Y, info = run("[Y, info] = exprjit('2*x+1', [1 2 3]);")
assert [float(v) for v in Y[0]] == [3, 5, 7]
assert field(info, "compiled") == 1
assert field(info, "nInstructions") > 0
assert field(info, "nVars") == 1
assert field(info, "elements") == 3
# Same source again: bytecode cache hit.
Y, info = run("[Y, info] = exprjit('2*x+1', [10]);")
assert float(Y[0, 0]) == 21
assert field(info, "cacheHit") == 1
# Two variables, ^ is power, broadcasting scalar y.
Y, info = run("[Y, info] = exprjit('x^2+y', [1 2 3], 10);")
assert [float(v) for v in Y[0]] == [11, 14, 19]
assert field(info, "nVars") == 2
# Whitelisted function and constant.
Y, info = run("[Y, info] = exprjit('sin(x)+pi', 0);")
assert abs(float(Y[0, 0]) - math.pi) < 1e-12
# Constant expression broadcasts to input shape.
Y, info = run("[Y, info] = exprjit('42', [1 2]);")
assert [float(v) for v in Y[0]] == [42, 42]
expect_error("[Y, info] = exprjit('w+1', [1]);")
expect_error("[Y, info] = exprjit('system(x)', [1]);")
expect_error("[Y, info] = exprjit('x+', [1]);")
expect_error("[Y, info] = exprjit('x+y', [1]);")
print("phase 876 exprjit: all tests passed")
