#!/usr/bin/env python3
"""Phase 284 tests: bintprog vs brute-force enumeration."""
import itertools

import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def lit(M):
    return "[" + "; ".join(" ".join(f"{v:.17g}" for v in row)
                            for row in np.atleast_2d(M)) + "]"


# Knapsack: values 3,2 weights 2,1 capacity 3 -> take both, f=-5.
env = run_source("[x, fval, flag] = bintprog([-3; -2], [2 1], 3);").env
assert np.array_equal(env["x"].ravel(), [1, 1])
assert env["fval"][0, 0] == -5 and env["flag"][0, 0] == 1
# Random knapsack + equality, checked against enumeration.
rng = np.random.default_rng(4)
n = 14
w = rng.integers(1, 10, n).astype(float)
val = rng.integers(1, 20, n).astype(float)
cap = 25.0
best, bestx = None, None
for bits in itertools.product([0, 1], repeat=n):
    x = np.array(bits, dtype=float)
    if w @ x <= cap and x.sum() >= 3:
        if best is None or -val @ x < best:
            best, bestx = -val @ x, x
src = (f"[x, fval, flag, out] = bintprog({lit(-val.reshape(-1,1))}, "
       f"{lit(np.vstack([w, -np.ones(n)]))}, [{cap:g}; -3]);")
env = run_source(src).env
assert env["flag"][0, 0] == 1
assert abs(env["fval"][0, 0] - best) < 1e-9
assert w @ env["x"].ravel() <= cap + 1e-9
assert env["out"].data[0][0]["nodes"][0, 0] >= 1
# Infeasible: x1 + x2 >= 3 with binary x.
env = run_source(
    "[x, fval, flag] = bintprog([1; 1], [-1 -1], -3);").env
assert env["flag"][0, 0] == -2
# Equality: exactly one selected, cheapest is item 2.
env = run_source(
    "[x, fval, flag] = bintprog([5; 3; 4], [], [], [1 1 1], 1);").env
assert np.array_equal(env["x"].ravel(), [0, 1, 0])
assert env["fval"][0, 0] == 3
# Unconstrained: negative coefficients take, positive leave.
env = run_source("[x, fval] = bintprog([-1; 2; -3]);").env
assert np.array_equal(env["x"].ravel(), [1, 0, 1])
assert env["fval"][0, 0] == -4
expect_error("[x, f] = bintprog([1; 1], [1 1 1], 1);")
expect_error("[x, f] = bintprog([1; 1], [], [], [], [], [0; 2]);")
print("phase 284 bintprog: all tests passed")
