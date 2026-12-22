#!/usr/bin/env python3
"""Phase 391 tests: firefly. Known global minima."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Rastrigin 2-D: global min 0 at origin.
env = run_source(
    "F = @(x) 20 + sum(x.^2 - 10*cos(2*pi*x)); "
    "[x, fval] = firefly(F, 2, [-5.12 -5.12], [5.12 5.12], "
    "'Seed', 3, 'PopSize', 40, 'MaxIter', 400);").env
assert env["fval"][0, 0] < 1e-4, env["fval"]
assert np.linalg.norm(env["x"]) < 0.05
# Sphere 3-D shifted to (1,-1,2): min 0.
src = ("[x, fval] = firefly(@(x) (x(1)-1)^2 + (x(2)+1)^2 "
       "+ (x(3)-2)^2, 3, [-5 -5 -5], [5 5 5], 'Seed', 5);")
e1 = run_source(src).env
e2 = run_source(src).env
assert e1["fval"][0, 0] < 1e-8, e1["fval"]
assert np.allclose(e1["x"], [[1, -1, 2]], atol=1e-3)
assert np.array_equal(e1["x"], e2["x"])  # seed replay exact
# Optimum on the bound: min (x-10)^2 on [-1,1] is 81 at x=1.
env = run_source(
    "[x, fval] = firefly(@(x) (x(1)-10)^2, 1, -1, 1, "
    "'Seed', 2);").env
assert abs(env["x"][0, 0] - 1) < 1e-4
assert abs(env["fval"][0, 0] - 81) < 1e-3
expect_error("[x, f] = firefly(@(x) sum(x.^2), 2, [-5 -5], [5 5], "
             "'Gamma', -1);")
expect_error("[x, f] = firefly(@(x) sum(x.^2), 2, [-5 -5], [5 5], "
             "'PopSize', 1);")
print("phase 391 firefly: all tests passed")
