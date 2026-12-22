#!/usr/bin/env python3
"""Phase 388 tests: dualannealing. Known global minima."""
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
    "[x, fval, flag] = dualannealing(F, 2, [-5.12 -5.12], "
    "[5.12 5.12], 'Seed', 3, 'MaxIter', 300);").env
assert env["fval"][0, 0] < 1e-6, env["fval"]
assert np.linalg.norm(env["x"]) < 1e-3
# Branin: global min 0.39788735772973816 at (-pi, 12.275) etc.
env = run_source(
    "F = @(x) (x(2) - 5.1/(4*pi^2)*x(1)^2 + 5/pi*x(1) - 6)^2 "
    "+ 10*(1 - 1/(8*pi))*cos(x(1)) + 10; "
    "[x, fval] = dualannealing(F, 2, [-5 0], [10 15], 'Seed', 8, "
    "'MaxIter', 300);").env
assert abs(env["fval"][0, 0] - 0.39788735772973816) < 1e-6, env["fval"]
# Seed replay exact.
src = ("[x, fval] = dualannealing(@(x) sum((x-2).^2), 2, "
       "[-5 -5], [5 5], 'Seed', 11, 'MaxIter', 100);")
e1 = run_source(src).env
e2 = run_source(src).env
assert np.array_equal(e1["x"], e2["x"])
assert e1["fval"][0, 0] < 1e-10
expect_error("[x, f] = dualannealing(@(x) sum(x.^2), 2, [-5 -5], "
             "[5 5], 'Visit', 3.5);")
expect_error("[x, f] = dualannealing(@(x) sum(x.^2), 2, [-5 -5], "
             "[5 5], 'Accept', 1);")
print("phase 388 dualannealing: all tests passed")
