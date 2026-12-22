#!/usr/bin/env python3
"""Phase 393 tests: bat. Known global minima."""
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
    "[x, fval] = bat(F, 2, [-5.12 -5.12], [5.12 5.12], "
    "'Seed', 3, 'PopSize', 40, 'MaxIter', 600);").env
assert env["fval"][0, 0] < 0.05, env["fval"]
assert np.linalg.norm(env["x"]) < 0.3
# Sphere 3-D shifted: min 0 at (1,-1,2); seed replay exact.
src = ("[x, fval] = bat(@(x) (x(1)-1)^2 + (x(2)+1)^2 "
       "+ (x(3)-2)^2, 3, [-5 -5 -5], [5 5 5], 'Seed', 5);")
e1 = run_source(src).env
e2 = run_source(src).env
assert e1["fval"][0, 0] < 1e-3, e1["fval"]
assert np.allclose(e1["x"], [[1, -1, 2]], atol=0.05)
assert np.array_equal(e1["x"], e2["x"])
expect_error("[x, f] = bat(@(x) sum(x.^2), 2, [-5 -5], [5 5], "
             "'PulseRate', 2);")
expect_error("[x, f] = bat(@(x) sum(x.^2), 2, [-5 -5], [5 5], "
             "'Fmax', 0);")
print("phase 393 bat: all tests passed")
