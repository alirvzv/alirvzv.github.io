#!/usr/bin/env python3
"""Phase 285 tests: particleswarm. Known global minima + seed replay."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Sphere in 3-D: global min 0 at origin.
env = run_source(
    "[x, fval, flag] = particleswarm(@(x) sum(x.^2), 3, "
    "[-5 -5 -5], [5 5 5], 'Seed', 1, 'MaxIter', 300);").env
assert env["fval"][0, 0] < 1e-8
assert np.linalg.norm(env["x"]) < 1e-4
# Rastrigin 2-D: many local minima, global 0 at origin.
env = run_source(
    "F = @(x) 20 + sum(x.^2 - 10*cos(2*pi*x)); "
    "[x, fval] = particleswarm(F, 2, [-5.12 -5.12], [5.12 5.12], "
    "'Seed', 2, 'SwarmSize', 60, 'MaxIter', 400);").env
assert env["fval"][0, 0] < 1e-4
assert np.linalg.norm(env["x"]) < 0.05
# Same seed reproduces exactly; different seed still solves sphere.
src = ("[x, fval] = particleswarm(@(x) sum((x-1).^2), 2, "
       "[-5 -5], [5 5], 'Seed', 7, 'MaxIter', 200);")
e1 = run_source(src).env
e2 = run_source(src).env
assert np.array_equal(e1["x"], e2["x"])
assert e1["fval"][0, 0] == e2["fval"][0, 0]
assert e1["fval"][0, 0] < 1e-8
# Optimum on the bound: min (x-10)^2 on [-1,1] -> x=1, f=81.
env = run_source(
    "[x, fval] = particleswarm(@(x) (x(1)-10)^2, 1, -1, 1, "
    "'Seed', 3, 'MaxIter', 200);").env
assert abs(env["x"][0, 0] - 1) < 1e-6
assert abs(env["fval"][0, 0] - 81) < 1e-6
expect_error("[x, f] = particleswarm(@(x) sum(x.^2), 2, [-5 -5]);")
expect_error("[x, f] = particleswarm(@(x) sum(x.^2), 2, "
             "[-5 -5], [5 inf]);")
expect_error("[x, f] = particleswarm(@(x) sum(x.^2), 0, -5, 5);")
print("phase 285 particleswarm: all tests passed")
