#!/usr/bin/env python3
"""Phase 389 tests: shgo. Known global minima, determinism."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Six-hump camel: global min -1.031628453489877, several local minima.
src = ("F = @(x) (4 - 2.1*x(1)^2 + x(1)^4/3)*x(1)^2 + x(1)*x(2) "
       "+ (-4 + 4*x(2)^2)*x(2)^2; "
       "[x, fval, flag, out] = shgo(F, 2, [-2 -1], [2 1]); "
       "nl = out.nLocalMinima;")
env = run_source(src).env
assert abs(env["fval"][0, 0] - (-1.031628453489877)) < 1e-8, env["fval"]
assert env["nl"][0, 0] >= 2, env["nl"]
# Deterministic: identical repeat.
e2 = run_source(src).env
assert np.array_equal(env["x"], e2["x"])
# Sphere shifted: min 0 at (1.5, -2.5).
env = run_source(
    "[x, fval] = shgo(@(x) (x(1)-1.5)^2 + (x(2)+2.5)^2, 2, "
    "[-5 -5], [5 5]);").env
assert np.allclose(env["x"], [[1.5, -2.5]], atol=1e-6), env["x"]
assert env["fval"][0, 0] < 1e-12
# Rastrigin 2-D: global min 0 at origin.
env = run_source(
    "F = @(x) 20 + sum(x.^2 - 10*cos(2*pi*x)); "
    "[x, fval] = shgo(F, 2, [-5.12 -5.12], [5.12 5.12], "
    "'MaxIter', 4);").env
assert env["fval"][0, 0] < 1e-6, env["fval"]
expect_error("[x, f] = shgo(@(x) sum(x.^2), 2, [-5 -5], [5 5], "
             "'SamplingMethod', 'random');")
expect_error("[x, f] = shgo(@(x) sum(x.^2), 2, [-5 -5], [5 inf]);")
print("phase 389 shgo: all tests passed")
