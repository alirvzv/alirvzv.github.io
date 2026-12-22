#!/usr/bin/env python3
"""Phase 387 tests: basinhopping. Known global minima."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Rastrigin 2-D from a corner start: global min 0 at origin.
env = run_source(
    "F = @(x) 20 + sum(x.^2 - 10*cos(2*pi*x)); "
    "[x, fval, flag] = basinhopping(F, 2, [-5.12 -5.12], "
    "[5.12 5.12], 'Seed', 4, 'MaxIter', 80, 'X0', [4.5 4.5]);").env
assert env["fval"][0, 0] < 1e-8, env["fval"]
assert np.linalg.norm(env["x"]) < 1e-4
assert env["flag"][0, 0] == 1
# Six-hump camel: global min -1.031628453489877 at (0.089842, -0.712656)
# and its mirror.
env = run_source(
    "F = @(x) (4 - 2.1*x(1)^2 + x(1)^4/3)*x(1)^2 + x(1)*x(2) "
    "+ (-4 + 4*x(2)^2)*x(2)^2; "
    "[x, fval] = basinhopping(F, 2, [-2 -1], [2 1], 'Seed', 6, "
    "'MaxIter', 60);").env
assert abs(env["fval"][0, 0] - (-1.031628453489877)) < 1e-8, env["fval"]
# Seed replay exact on a shifted sphere (min 0 at (1, -1)).
src = ("[x, fval] = basinhopping(@(x) (x(1)-1)^2 + (x(2)+1)^2, "
       "2, [-5 -5], [5 5], 'Seed', 9, 'MaxIter', 15);")
e1 = run_source(src).env
e2 = run_source(src).env
assert np.array_equal(e1["x"], e2["x"])
assert e1["fval"][0, 0] < 1e-12
expect_error("[x, f] = basinhopping(@(x) sum(x.^2), 2, [-5 -5], "
             "[5 5], 'X0', [9 0]);")
expect_error("[x, f] = basinhopping(@(x) sum(x.^2), 2, [-5 -5], "
             "[5 5], 'Temperature', 0);")
print("phase 387 basinhopping: all tests passed")
