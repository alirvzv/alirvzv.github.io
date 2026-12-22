#!/usr/bin/env python3
"""Phase 395 tests: whale. Known global minima."""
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
    "[x, fval] = whale(F, 2, [-5.12 -5.12], [5.12 5.12], "
    "'Seed', 3, 'PopSize', 40, 'MaxIter', 400);").env
assert env["fval"][0, 0] < 1e-4, env["fval"]
assert np.linalg.norm(env["x"]) < 0.05
# Rosenbrock 2-D: min 0 at (1,1).
env = run_source(
    "F = @(x) 100*(x(2)-x(1)^2)^2 + (1-x(1))^2; "
    "[x, fval] = whale(F, 2, [-3 -3], [3 3], 'Seed', 4, "
    "'PopSize', 40, 'MaxIter', 500);").env
assert env["fval"][0, 0] < 1e-4, env["fval"]
assert np.allclose(env["x"], [[1, 1]], atol=0.05)
# Sphere shifted: min 0 at (1.5,-2.5); seed replay exact.
src = ("[x, fval] = whale(@(x) (x(1)-1.5)^2 + (x(2)+2.5)^2, "
       "2, [-5 -5], [5 5], 'Seed', 7);")
e1 = run_source(src).env
e2 = run_source(src).env
assert e1["fval"][0, 0] < 1e-6, e1["fval"]
assert np.array_equal(e1["x"], e2["x"])
expect_error("[x, f] = whale(@(x) sum(x.^2), 2, [-5 -5], [5 5], "
             "'Spiral', 0);")
print("phase 395 whale: all tests passed")
