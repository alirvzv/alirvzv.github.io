#!/usr/bin/env python3
"""Phase 280 tests: fminunc. Known minima."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Quadratic bowl: min at (1,2), f=0, hessinv = diag(1/2, 1/8).
env = run_source(
    "[x, fval, flag, out, g, H] = fminunc("
    "@(x) (x(1)-1)^2 + 4*(x(2)-2)^2, [0; 0]);").env
assert np.allclose(env["x"].ravel(), [1, 2], atol=1e-7)
assert abs(env["fval"][0, 0]) < 1e-14
assert env["flag"][0, 0] == 1
assert np.linalg.norm(env["g"]) < 1e-6
assert np.allclose(np.diag(env["H"]), [0.5, 0.125], atol=1e-4)
assert env["out"].data[0][0]["algorithm"] == "BFGS"
# Rosenbrock: min at (1,1), f=0.
env = run_source(
    "[x, fval, flag] = fminunc("
    "@(x) 100*(x(2)-x(1)^2)^2 + (1-x(1))^2, [-1.2; 1], "
    "'MaxIter', 1000);").env
assert np.allclose(env["x"].ravel(), [1, 1], atol=1e-5)
assert env["fval"][0, 0] < 1e-10 and env["flag"][0, 0] == 1
# Row-vector x0 keeps its shape; struct options accepted.
env = run_source(
    "[x, fval] = fminunc(@(x) sum((x-3).^2), [0 0 0], "
    "struct('MaxIter', 200));").env
assert env["x"].shape == (1, 3)
assert np.allclose(env["x"].ravel(), [3, 3, 3], atol=1e-7)
# MaxIter=1 cannot finish Rosenbrock: flag 0.
env = run_source(
    "[x, fval, flag] = fminunc("
    "@(x) 100*(x(2)-x(1)^2)^2 + (1-x(1))^2, [-1.2; 1], "
    "'MaxIter', 1);").env
assert env["flag"][0, 0] == 0
expect_error("[x, f] = fminunc(@(x) x, [1; nan]);")
expect_error("[x, f] = fminunc(@(x) [x x], [1; 1]);")
expect_error("[x, f] = fminunc(@(x) sum(x.^2), [1; 1], 'Bogus', 1);")
print("phase 280 fminunc: all tests passed")
