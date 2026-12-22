#!/usr/bin/env python3
"""Phase 480 tests: workforce vs brute-force enumeration of starts."""
import itertools
import random

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def brute(demand, lengths, costs):
    T, K = len(demand), len(lengths)
    hi = max(demand)
    best = float("inf")
    for xs in itertools.product(range(hi + 1), repeat=T * K):
        cov = [0] * T
        cost = 0.0
        for t in range(T):
            for k in range(K):
                x = xs[t * K + k]
                cost += x * costs[k]
                for u in range(t, min(T, t + lengths[k])):
                    cov[u] += x
        if all(cov[u] >= demand[u] for u in range(T)):
            best = min(best, cost)
    return best


def vstr(v):
    return "[" + " ".join(str(x) for x in v) + "]"


# Hand case: demand [2 2 2], shift length 2 cost 1 -> 4 workers
# (2 starting period 1, 2 starting period 3, or symmetric).
src = "[c, info] = workforce([2 2 2], 2, 1); "
assert num(src + "x = c;") == 4
assert num(src + "x = info.totalWorkers;") == 4
# Length-3 shift at 1.4 beats two length-2 shifts: 2 x 1.4 = 2.8.
src = "[c, info] = workforce([2 2 2], [2 3], [1 1.4]); "
assert abs(num(src + "x = c;") - 2.8) < 1e-9
assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
assert num(src + "x = info.violations;") == 0
rng = random.Random(480)
for trial in range(8):
    T = 5
    demand = [rng.randint(0, 2) for _ in range(T)]
    lengths = [2, 3]
    costs = [1.0, 1.3]
    src = (f"[c, info] = workforce({vstr(demand)}, {vstr(lengths)}, "
           f"{vstr(costs)}); ")
    got, want = num(src + "x = c;"), brute(demand, lengths, costs)
    assert abs(got - want) < 1e-9, (trial, demand, got, want)
    cov = val(src + "x = info.coverage;", "x").ravel()
    assert all(cov[u] >= demand[u] for u in range(T))
# Zero demand costs nothing.
assert num("[c, i] = workforce([0 0 0], 2); x = c;") == 0
expect_error("[c, i] = workforce([2 -1], 2);")
expect_error("[c, i] = workforce([2 1], 0);")
expect_error("[c, i] = workforce([2 1], [2 3], [1]);")
print("phase 480 workforce: all tests passed")
