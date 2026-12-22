#!/usr/bin/env python3
"""Phase 390 tests: cmaes. Known minima incl. ill-conditioned."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Ill-conditioned ellipsoid: sum 10^(2(i-1)) x_i^2, i=1..4,
# condition 1e6, global min 0 at origin.  CMA-ES territory.
env = run_source(
    "F = @(x) x(1)^2 + 100*x(2)^2 + 10000*x(3)^2 "
    "+ 1000000*x(4)^2; "
    "[x, fval] = cmaes(F, 4, [-3 -3 -3 -3], [3 3 3 3], "
    "'Seed', 2, 'X0', [2 2 2 2]);").env
assert env["fval"][0, 0] < 1e-10, env["fval"]
assert np.linalg.norm(env["x"]) < 1e-4
# Rosenbrock 2-D: min 0 at (1,1).
env = run_source(
    "F = @(x) 100*(x(2)-x(1)^2)^2 + (1-x(1))^2; "
    "[x, fval] = cmaes(F, 2, [-3 -3], [3 3], 'Seed', 4, "
    "'X0', [-1 1]);").env
assert env["fval"][0, 0] < 1e-10, env["fval"]
assert np.allclose(env["x"], [[1, 1]], atol=1e-4)
# Sphere 5-D shifted to (1,...): min 0.
src = ("[x, fval] = cmaes(@(x) sum((x-1).^2), 5, "
       "[-5 -5 -5 -5 -5], [5 5 5 5 5], 'Seed', 6);")
e1 = run_source(src).env
e2 = run_source(src).env
assert e1["fval"][0, 0] < 1e-12, e1["fval"]
assert np.array_equal(e1["x"], e2["x"])  # seed replay exact
expect_error("[x, f] = cmaes(@(x) sum(x.^2), 2, [-5 -5], [5 5], "
             "'Sigma', -1);")
expect_error("[x, f] = cmaes(@(x) sum(x.^2), 2, [-5 -5], [5 5], "
             "'PopSize', 2);")
print("phase 390 cmaes: all tests passed")
