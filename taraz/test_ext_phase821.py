#!/usr/bin/env python3
"""Phase 821 tests: vrpgensavings. Hand instance + brute-force
optimum on a seeded small instance (independent reference)."""
import itertools
import math
import numpy as np
from mr import run_source, EvalError

def env(src):
    return run_source(src).env

def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Depot origin; customers (1,0),(2,0),(-1,0),(-2,0), demand 1,
# capacity 2. Optimum: east pair + west pair, total 4+4=8.
D = ("[0 1 2 1 2; 1 0 1 2 3; 2 1 0 3 4; 1 2 3 0 1; "
     "2 3 4 1 0]")
e = env(f"[routes,total,info]=vrpgensavings({D},[1 1 1 1],2);")
assert abs(e["total"][0, 0] - 8.0) < 1e-9, e["total"]
cells = [c.ravel().tolist() for c in e["routes"].data[0]]
seen = sorted(int(v) for c in cells for v in c[1:-1])
assert seen == [2, 3, 4, 5]
info = e["info"].data[0][0]
assert info["starts"].shape == (9, 4)
assert np.all(info["loads"] <= 2)

# Seeded random instance, 7 customers: compare against brute-force
# optimum over all set partitions into feasible ordered routes,
# and against plain vrpsavings (must not be worse).
rng = np.random.default_rng(20261222)
pts = np.vstack([[0.0, 0.0], rng.uniform(-10, 10, size=(7, 2))])
Dm = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
demand = np.array([2, 1, 3, 1, 2, 1, 2], dtype=float)
cap = 5.0
def mat_str(M):
    return "[" + "; ".join(
        " ".join(repr(float(v)) for v in row) for row in M) + "]"
src = (f"[routes,total,info]=vrpgensavings({mat_str(Dm)},"
       f"[2 1 3 1 2 1 2],5);"
       f"[r0,t0]=vrpsavings({mat_str(Dm)},[2 1 3 1 2 1 2],5);")
e = env(src)
total = e["total"][0, 0]
assert total <= e["t0"][0, 0] + 1e-9, (total, e["t0"])
cells = [c.ravel().tolist() for c in e["routes"].data[0]]
seen = sorted(int(v) for c in cells for v in c[1:-1])
assert seen == list(range(2, 9))
recomputed = 0.0
for c in cells:
    nodes = [int(v) - 1 for v in c]
    assert sum(demand[v - 1] for v in nodes[1:-1]) <= cap + 1e-9
    recomputed += sum(Dm[u, v] for u, v in zip(nodes, nodes[1:]))
assert abs(recomputed - total) < 1e-9

# Brute-force optimum: best route cost per feasible subset, then
# set-partition DP.
cust = list(range(7))
best_subset = {}
for r in range(1, 8):
    for subset in itertools.combinations(cust, r):
        if sum(demand[i] for i in subset) > cap:
            continue
        best = math.inf
        for perm in itertools.permutations(subset):
            nodes = [0] + [i + 1 for i in perm] + [0]
            best = min(best, sum(Dm[u, v]
                                 for u, v in zip(nodes, nodes[1:])))
        best_subset[frozenset(subset)] = best
from functools import lru_cache
@lru_cache(maxsize=None)
def dp(remaining):
    if not remaining:
        return 0.0
    first = min(remaining)
    return min(cost + dp(remaining - subset)
               for subset, cost in best_subset.items()
               if first in subset)
optimum = dp(frozenset(cust))
assert total >= optimum - 1e-9, (total, optimum)
assert total <= optimum * 1.15, (total, optimum)  # near-optimal

expect_error(f"vrpgensavings({D},[1 1 1 5],2);")  # demand>cap
expect_error("vrpgensavings([0 1 2;1 0 1],[1],2);")  # not square
print("phase821 ok")
