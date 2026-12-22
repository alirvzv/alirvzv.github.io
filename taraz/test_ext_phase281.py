#!/usr/bin/env python3
"""Phase 281 tests: fminimax. Hand-solved minimax problems."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# min max((x-1)^2, (x+1)^2): balance at x=0, max=1, both active.
env = run_source(
    "[x, fval, mx, flag, out] = fminimax("
    "@(x) [(x(1)-1)^2; (x(1)+1)^2], 2);").env
assert abs(env["x"][0, 0]) < 1e-6
assert abs(env["mx"][0, 0] - 1) < 1e-8
assert env["flag"][0, 0] == 1
assert sorted(env["out"].data[0][0]["active"].ravel()) == [1, 2]
# Chebyshev line fit: fit a+b*t to (0,0),(1,1),(2,0); best uniform
# error is 1/2 with a=1/2, b=0 (residuals -1/2, +1/2, -1/2).
env = run_source(
    "F = @(x) [abs(x(1)); abs(x(1)+x(2)-1); abs(x(1)+2*x(2))]; "
    "[x, fval, mx, flag] = fminimax(F, [0; 0]);").env
assert abs(env["mx"][0, 0] - 0.5) < 1e-6
assert np.allclose(env["x"].ravel(), [0.5, 0], atol=1e-5)
# Bound active: min max((x-2)^2, x^2) s.t. x<=0.5 -> x=0.5, max=2.25.
env = run_source(
    "[x, fval, mx, flag] = fminimax("
    "@(x) [(x(1)-2)^2; x(1)^2], 0, [], [], [], [], [], 0.5);").env
assert abs(env["x"][0, 0] - 0.5) < 1e-6
assert abs(env["mx"][0, 0] - 2.25) < 1e-7
# Linear constraint: min max(x1^2, x2^2) s.t. x1+x2>=2 -> (1,1), max 1.
env = run_source(
    "[x, fval, mx, flag] = fminimax(@(x) [x(1)^2; x(2)^2], [0; 0], "
    "[-1 -1], -2);").env
assert np.allclose(env["x"].ravel(), [1, 1], atol=1e-6)
assert abs(env["mx"][0, 0] - 1) < 1e-8
expect_error("[x, f, m] = fminimax(@(x) [x(1); x(1)], [0; 0], "
             "[1 1 1], 1);")
expect_error("[x, f, m] = fminimax(@(x) 1, 0, [], [], [], [], 2, 1);")
print("phase 281 fminimax: all tests passed")
