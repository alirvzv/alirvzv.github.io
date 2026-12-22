#!/usr/bin/env python3
"""Phase 397 tests: tabusearch TSP vs exact Held-Karp / geometry."""
import itertools
import math

import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def held_karp(D):
    n = len(D)
    INF = float("inf")
    dp = {(1 << j, j): D[0][j] for j in range(1, n)}
    for size in range(2, n):
        for subset in itertools.combinations(range(1, n), size):
            mask = sum(1 << j for j in subset)
            for j in subset:
                prev = mask & ~(1 << j)
                dp[mask, j] = min(
                    dp[prev, k] + D[k][j] for k in subset if k != j)
    full = (1 << n) - 2
    return min(dp[full, j] + D[j][0] for j in range(1, n))


def mat_src(D):
    rows = [" ".join(repr(float(v)) for v in row) for row in D]
    return "[" + "; ".join(rows) + "]"


# Hand example: optimum 23 via 1-2-4-3-1.
env = run_source(
    "[tour, cost] = tabusearch([0 2 9 10; 2 0 6 4; 9 6 0 8; "
    "10 4 8 0]);").env
assert env["cost"][0, 0] == 23
assert sorted(env["tour"][0].tolist()) == [1, 2, 3, 4]
assert env["tour"][0, 0] == 1
# Random Euclidean instance, n=13: compare with exact Held-Karp.
rng = np.random.default_rng(42)
pts = rng.random((13, 2)) * 10
D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
env = run_source(
    f"[tour, cost, flag, out] = tabusearch({mat_src(D)}, "
    "'MaxIter', 3000); ic = out.initialCost;").env
opt = held_karp(D.tolist())
assert abs(env["cost"][0, 0] - opt) < 1e-9, (env["cost"], opt)
tour = [int(v) - 1 for v in env["tour"][0]]
assert sorted(tour) == list(range(13)) and tour[0] == 0
recomputed = sum(D[tour[i], tour[(i + 1) % 13]] for i in range(13))
assert abs(recomputed - env["cost"][0, 0]) < 1e-9
assert env["ic"][0, 0] >= env["cost"][0, 0]
# Points on a circle radius 5, shuffled: optimal tour is the
# circular order, cost n * 2 * 5 * sin(pi/n).
n = 12
ang = 2 * math.pi * np.arange(n) / n
pts = 5 * np.column_stack([np.cos(ang), np.sin(ang)])
perm = [0, 5, 2, 8, 1, 11, 4, 7, 3, 10, 6, 9]
pts = pts[perm]
D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
env = run_source(f"[tour, cost] = tabusearch({mat_src(D)});").env
assert abs(env["cost"][0, 0] - n * 10 * math.sin(math.pi / n)) < 1e-9
expect_error("[tour, cost] = tabusearch([0 1 2; 3 0 1; 2 1 0]);")
expect_error("[tour, cost] = tabusearch([0 1; 1 0]);")
expect_error("[tour, cost] = tabusearch([0 -1 2; -1 0 1; 2 1 0]);")
print("phase 397 tabusearch: all tests passed")
