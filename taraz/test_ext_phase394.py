#!/usr/bin/env python3
"""Phase 394 tests: greywolf. Known global minima."""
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
    "[x, fval] = greywolf(F, 2, [-5.12 -5.12], [5.12 5.12], "
    "'Seed', 3, 'PopSize', 40, 'MaxIter', 400);").env
assert env["fval"][0, 0] < 1e-3, env["fval"]
assert np.linalg.norm(env["x"]) < 0.05
# Ackley 3-D: global min 0 at origin.
env = run_source(
    "F = @(x) -20*exp(-0.2*sqrt(sum(x.^2)/3)) "
    "- exp(sum(cos(2*pi*x))/3) + 20 + exp(1); "
    "[x, fval] = greywolf(F, 3, [-5 -5 -5], [5 5 5], 'Seed', 5);").env
assert env["fval"][0, 0] < 0.02, env["fval"]
# Sphere shifted: min 0 at (1.5,-2.5); seed replay exact.
src = ("[x, fval] = greywolf(@(x) (x(1)-1.5)^2 + (x(2)+2.5)^2, "
       "2, [-5 -5], [5 5], 'Seed', 7);")
e1 = run_source(src).env
e2 = run_source(src).env
assert e1["fval"][0, 0] < 1e-5, e1["fval"]
assert np.array_equal(e1["x"], e2["x"])
expect_error("[x, f] = greywolf(@(x) sum(x.^2), 2, [-5 -5], "
             "[5 5], 'Seed', -1);")
print("phase 394 greywolf: all tests passed")
