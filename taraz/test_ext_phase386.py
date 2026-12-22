#!/usr/bin/env python3
"""Phase 386 tests: differentialevolution. Known global minima."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Rastrigin 2-D: global min 0 at origin among many local minima.
env = run_source(
    "F = @(x) 20 + sum(x.^2 - 10*cos(2*pi*x)); "
    "[x, fval, flag, out] = differentialevolution(F, 2, "
    "[-5.12 -5.12], [5.12 5.12], 'Seed', 3);").env
assert env["fval"][0, 0] < 1e-8, env["fval"]
assert np.linalg.norm(env["x"]) < 1e-4
assert env["flag"][0, 0] == 1
# Ackley 3-D: global min 0 at origin.
env = run_source(
    "F = @(x) -20*exp(-0.2*sqrt(sum(x.^2)/3)) "
    "- exp(sum(cos(2*pi*x))/3) + 20 + exp(1); "
    "[x, fval] = differentialevolution(F, 3, [-5 -5 -5], "
    "[5 5 5], 'Seed', 5);").env
assert env["fval"][0, 0] < 1e-6, env["fval"]
assert np.linalg.norm(env["x"]) < 1e-3
# Shifted sphere: min 0 at (1.5, -2.5).
src = ("[x, fval] = differentialevolution("
       "@(x) (x(1)-1.5)^2 + (x(2)+2.5)^2, 2, [-5 -5], [5 5], "
       "'Seed', 7);")
e1 = run_source(src).env
e2 = run_source(src).env
assert np.allclose(e1["x"], [[1.5, -2.5]], atol=1e-6)
assert e1["fval"][0, 0] < 1e-12
assert np.array_equal(e1["x"], e2["x"])  # seed replay exact
# Optimum outside box: min (x-10)^2 on [-1,1] is 81 at x=1.
env = run_source(
    "[x, fval] = differentialevolution(@(x) (x(1)-10)^2, 1, "
    "-1, 1, 'Seed', 2);").env
assert abs(env["x"][0, 0] - 1) < 1e-8
assert abs(env["fval"][0, 0] - 81) < 1e-8
expect_error("[x, f] = differentialevolution(@(x) sum(x.^2), 2, "
             "[-5 -5], [5 5], 'Crossover', 2);")
expect_error("[x, f] = differentialevolution(@(x) sum(x.^2), 2, "
             "[5 5], [-5 -5]);")
expect_error("[x, f] = differentialevolution(@(x) sum(x.^2), 2, "
             "[-5 -5]);")
print("phase 386 differentialevolution: all tests passed")
