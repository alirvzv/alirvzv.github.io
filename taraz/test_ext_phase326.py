#!/usr/bin/env python3
"""Phase 326 tests: wagnerwhitin vs brute-force enumeration."""
import itertools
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


def brute(D, K, h, c, cap):
    T = len(D)
    best = None
    ranges = [range(min(cap[t], sum(D)) + 1) for t in range(T)]
    for q in itertools.product(*ranges):
        inv, ok, cost = 0, True, 0.0
        for t in range(T):
            inv += q[t] - D[t]
            if inv < 0:
                ok = False
                break
            cost += (K if q[t] > 0 else 0) + c * q[t] + h * inv
        if ok and inv == 0:
            best = cost if best is None else min(best, cost)
    return best


# Hand case: D=[10 20 10], K=100, h=1, c=0, uncapacitated.
# One setup at t1: 100 + holding (30+10) = 140. Setups t1,t3:
# 200 + holding 20 = 220. Three setups: 300. Optimum 140, q=40,0,0.
src = "[q, cost, info] = wagnerwhitin([10 20 10], 100, 1, 0, Inf); "
assert list(val(src + "x = q;", "x").ravel()) == [40, 0, 0]
assert abs(float(val(src + "x = cost;", "x")[0, 0]) - 140) < 1e-9
assert list(val(src + "x = info.inventory;", "x").ravel()) == [30, 10, 0]
# Capacity 25: two setups at t1,t2 need q1+q2=40, q2<=25 so
# q1>=15; holding = (q1-10)+10, total 200+q1, minimised at
# q=(15,25,0) -> 215. Three setups cost 300, q=(25,15,0) 225.
src2 = "[q, cost] = wagnerwhitin([10 20 10], 100, 1, 0, 25); "
assert list(val(src2 + "x = q;", "x").ravel()) == [15, 25, 0]
assert abs(float(val(src2 + "x = cost;", "x")[0, 0]) - 215) < 1e-9
random.seed(326)
for trial in range(4):
    T = 4
    D = [random.randint(0, 4) for _ in range(T)]
    K, h, c = 7, 1, 2
    cap = [random.randint(3, 6) for _ in range(T)]
    if sum(cap) < sum(D):
        cap[-1] += sum(D) - sum(cap)
    # ensure cumulative feasibility by construction: bump early caps
    cum_d = cum_c = 0
    for t in range(T):
        cum_d += D[t]
        cum_c += cap[t]
        if cum_c < cum_d:
            cap[t] += cum_d - cum_c
            cum_c = cum_d
    srcr = (f"[q, cost, info] = wagnerwhitin("
            f"[{' '.join(map(str, D))}], {K}, {h}, {c}, "
            f"[{' '.join(map(str, cap))}]); ")
    cost = float(val(srcr + "x = cost;", "x")[0, 0])
    assert abs(cost - brute(D, K, h, c, cap)) < 1e-9, (trial, D, cap)
    q = val(srcr + "x = q;", "x").ravel()
    inv = val(srcr + "x = info.inventory;", "x").ravel()
    run_inv = 0
    for t in range(T):
        assert q[t] <= cap[t] + 1e-9
        run_inv += q[t] - D[t]
        assert run_inv >= 0 and abs(run_inv - inv[t]) < 1e-9
    assert run_inv == 0
# Zero-inventory property uncapacitated: q(t)>0 => entering inv 0.
src3 = "[q, cost, info] = wagnerwhitin([5 0 8 3 6], 20, 2, 1, Inf); "
q3 = val(src3 + "x = q;", "x").ravel()
inv3 = val(src3 + "x = info.inventory;", "x").ravel()
entering = [0] + list(inv3[:-1])
assert all(q3[t] == 0 or entering[t] == 0 for t in range(5))
expect_error("q = wagnerwhitin([10 20], 100, 1, 0, 5);")
expect_error("q = wagnerwhitin([10.5 20], 100, 1, 0, Inf);")
expect_error("q = wagnerwhitin([10 20], -1, 1, 0, Inf);")
print("phase 326 wagnerwhitin: all tests passed")
