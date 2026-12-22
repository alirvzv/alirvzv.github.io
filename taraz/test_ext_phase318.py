#!/usr/bin/env python3
"""Phase 318 tests: vrpcw vs brute-force CVRP optimum (small n)."""
import itertools
import math
import random

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def brute(D, demand, cap):
    """Exact CVRP: set-partition DP over customer subsets."""
    n = len(demand)
    route_cost = {}
    for mask in range(1, 1 << n):
        cust = [i for i in range(n) if mask >> i & 1]
        if sum(demand[i] for i in cust) > cap:
            continue
        best = min(
            D[0][p[0] + 1]
            + sum(D[p[k] + 1][p[k + 1] + 1] for k in range(len(p) - 1))
            + D[p[-1] + 1][0]
            for p in itertools.permutations(cust))
        route_cost[mask] = best
    dp = {0: 0.0}
    for mask in range(1 << n):
        if mask not in dp:
            continue
        rest = ((1 << n) - 1) ^ mask
        sub = rest
        while sub:
            if sub in route_cost:
                nm = mask | sub
                dp[nm] = min(dp.get(nm, 1e18),
                             dp[mask] + route_cost[sub])
            sub = (sub - 1) & rest
    return dp[(1 << n) - 1]


def matlab_mat(D):
    return "[" + "; ".join(" ".join(repr(x) for x in row)
                            for row in D) + "]"


random.seed(318)
for trial in range(5):
    n = 6
    pts = [(0.0, 0.0)] + [(random.uniform(-10, 10),
                           random.uniform(-10, 10))
                          for _ in range(n)]
    D = [[math.hypot(x1 - x2, y1 - y2) for x2, y2 in pts]
         for x1, y1 in pts]
    demand = [random.randint(1, 3) for _ in range(n)]
    cap = 5
    src = (f"[routes, total, info] = vrpcw({matlab_mat(D)}, "
           f"[{' '.join(map(str, demand))}], {cap}); ")
    total = float(val(src + "x = total;", "x")[0, 0])
    cw = float(val(src + "x = info.cwTotal;", "x")[0, 0])
    opt = brute(D, demand, cap)
    assert total <= cw + 1e-9            # improvement never hurts
    assert total >= opt - 1e-9           # cannot beat the optimum
    loads = val(src + "x = info.loads;", "x").ravel()
    assert all(l <= cap + 1e-9 for l in loads)
    assert abs(loads.sum() - sum(demand)) < 1e-9
# Hand case: depot + customers on a line at 1, 2, 3 (nodes 2,3,4),
# demand 1 each, capacity 3: one route 1-2-3-4-1 costs 1+1+1+3 = 6.
D = [[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 0, 1], [3, 2, 1, 0]]
src = f"[routes, total, info] = vrpcw({matlab_mat(D)}, [1 1 1], 3); "
assert abs(float(val(src + "x = total;", "x")[0, 0]) - 6) < 1e-9
assert float(val(src + "x = info.nRoutes;", "x")[0, 0]) == 1
# Capacity 1 forces three solo routes: 2*(1+2+3) = 12.
src1 = f"[routes, total] = vrpcw({matlab_mat(D)}, [1 1 1], 1); "
assert abs(float(val(src1 + "x = total;", "x")[0, 0]) - 12) < 1e-9
expect_error("r = vrpcw([0 1; 1 0], [5], 2);")
expect_error("r = vrpcw([0 1; 1 1], [1], 2);")
expect_error("r = vrpcw([0 1; 1 0], [1 1], 2);")
print("phase 318 vrpcw: all tests passed")
