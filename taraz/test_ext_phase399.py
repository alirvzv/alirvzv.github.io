#!/usr/bin/env python3
"""Phase 399 tests: grasp knapsack vs brute-force optimum."""
import itertools

import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def brute(values, weights, capacity):
    best = 0.0
    for mask in range(1 << len(values)):
        idx = [i for i in range(len(values)) if mask >> i & 1]
        if sum(weights[i] for i in idx) <= capacity:
            best = max(best, sum(values[i] for i in idx))
    return best


def vec_src(v):
    return "[" + " ".join(repr(float(x)) for x in v) + "]"


# Hand instance: capacity 50, optimum 220 = items 2+3 (20+30).
env = run_source(
    "[x, value, flag, out] = grasp([60 100 120], [10 20 30], 50); "
    "tw = out.totalWeight;").env
assert env["value"][0, 0] == 220
assert env["x"][0].tolist() == [0, 1, 1]
assert env["tw"][0, 0] == 50
# Random instance n=16 vs brute force (2^16 subsets).
rng = np.random.default_rng(7)
values = rng.integers(5, 60, size=16).astype(float)
weights = rng.integers(3, 30, size=16).astype(float)
capacity = float(int(0.45 * weights.sum()))
env = run_source(
    f"[x, value, flag, out] = grasp({vec_src(values)}, "
    f"{vec_src(weights)}, {capacity}, 'Seed', 3, "
    "'MaxIter', 500); tw = out.totalWeight;").env
assert env["value"][0, 0] == brute(values, weights, capacity)
assert env["tw"][0, 0] <= capacity
assert set(env["x"][0].tolist()) <= {0.0, 1.0}
assert abs(float(values @ env["x"][0]) - env["value"][0, 0]) < 1e-9
# Pure greedy (Alpha 0) is deterministic and feasible; seed replay.
src = (f"[x, value] = grasp({vec_src(values)}, {vec_src(weights)}, "
       f"{capacity}, 'Seed', 9, 'Alpha', 0);")
e1 = run_source(src).env
e2 = run_source(src).env
assert np.array_equal(e1["x"], e2["x"])
assert float(weights @ e1["x"][0]) <= capacity
# Nothing fits: value 0, empty selection.
env = run_source("[x, value] = grasp([10 20], [5 6], 4);").env
assert env["value"][0, 0] == 0 and env["x"][0].tolist() == [0, 0]
expect_error("[x, v] = grasp([1 2], [1], 10);")
expect_error("[x, v] = grasp([1 2], [1 -1], 10);")
expect_error("[x, v] = grasp([1 2], [1 1], -5);")
expect_error("[x, v] = grasp([1 2], [1 1], 10, 'Alpha', 2);")
print("phase 399 grasp: all tests passed")
