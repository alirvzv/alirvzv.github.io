#!/usr/bin/env python3
"""Phase 282 tests: patternsearch. Known (nonsmooth) minima."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Nonsmooth L1: min |x1-1| + |x2+2| at (1,-2), f=0.
env = run_source(
    "[x, fval, flag] = patternsearch("
    "@(x) abs(x(1)-1) + abs(x(2)+2), [0; 0]);").env
assert np.allclose(env["x"].ravel(), [1, -2], atol=1e-6)
assert env["fval"][0, 0] < 1e-6 and env["flag"][0, 0] == 1
# Rosenbrock valley, derivative-free.
env = run_source(
    "[x, fval, flag] = patternsearch("
    "@(x) 100*(x(2)-x(1)^2)^2 + (1-x(1))^2, [-1.2; 1], "
    "[], [], [], [], [], [], 'MaxIter', 5000, 'TolMesh', 1e-7);").env
assert np.allclose(env["x"].ravel(), [1, 1], atol=1e-3)
assert env["fval"][0, 0] < 1e-5
# Bound active: min (x-3)^2, x<=1 -> x=1, f=4.
env = run_source(
    "[x, fval] = patternsearch(@(x) (x(1)-3)^2, 0, "
    "[], [], [], [], [], 1);").env
assert abs(env["x"][0, 0] - 1) < 1e-7
assert abs(env["fval"][0, 0] - 4) < 1e-9
# Linear constraint: min x1^2+x2^2 s.t. x1+x2>=2 from feasible (2,0).
env = run_source(
    "[x, fval] = patternsearch(@(x) sum(x.^2), [2; 0], "
    "[-1 -1], -2);").env
assert np.allclose(env["x"].ravel(), [1, 1], atol=1e-5)
assert abs(env["fval"][0, 0] - 2) < 1e-8
expect_error("[x, f] = patternsearch(@(x) sum(x.^2), [0; 0], "
             "[-1 -1], -2);")
expect_error("[x, f] = patternsearch(@(x) sum(x.^2), [0; 0], "
             "[], [], [], [], 2, 1);")
print("phase 282 patternsearch: all tests passed")
