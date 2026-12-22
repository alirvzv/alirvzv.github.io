#!/usr/bin/env python3
"""Phase 325 tests: facilityloc vs brute-force subset enumeration."""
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


def brute(f, C):
    n, m = len(C), len(f)
    best = None
    for r in range(1, m + 1):
        for S in itertools.combinations(range(m), r):
            cost = sum(f[j] for j in S) + sum(
                min(C[i][j] for j in S) for i in range(n))
            best = cost if best is None else min(best, cost)
    return best


def matlab_mat(C):
    return "[" + "; ".join(" ".join(repr(x) for x in row)
                            for row in C) + "]"


# Hand case: three customers each cheap at own site; f=10 each:
# open all: 30 + 3 = 33; open two: 20 + 1+1+9 = 31; open one:
# 10 + 1+9+9 = 29. Optimum 29 with a single facility.
src = ("[open, assign, cost, info] = facilityloc([10 10 10], "
       "[1 9 9; 9 1 9; 9 9 1]); ")
assert abs(float(val(src + "x = cost;", "x")[0, 0]) - 29) < 1e-9
assert float(val(src + "x = info.nOpen;", "x")[0, 0]) == 1
# Cheap fixed cost flips it: f=1: open all, 3+3 = 6.
src2 = ("[open, assign, cost] = facilityloc([1 1 1], "
        "[1 9 9; 9 1 9; 9 9 1]); ")
assert abs(float(val(src2 + "x = cost;", "x")[0, 0]) - 6) < 1e-9
assert list(val(src2 + "x = open;", "x").ravel()) == [1, 2, 3]
assert list(val(src2 + "x = assign;", "x").ravel()) == [1, 2, 3]
random.seed(325)
for trial in range(4):
    n, m = 6, 5
    f = [random.randint(5, 30) for _ in range(m)]
    C = [[random.randint(1, 20) for _ in range(m)]
         for _ in range(n)]
    srcr = (f"[open, assign, cost, info] = facilityloc("
            f"[{' '.join(map(str, f))}], {matlab_mat(C)}); ")
    cost = float(val(srcr + "x = cost;", "x")[0, 0])
    assert abs(cost - brute(f, C)) < 1e-9, (trial, cost)
    lp = float(val(srcr + "x = info.lpBound;", "x")[0, 0])
    assert lp <= cost + 1e-9
    gap = float(val(srcr + "x = info.gap;", "x")[0, 0])
    assert abs(gap - (cost - lp) / cost) < 1e-9
    assign = [int(v) - 1 for v in val(srcr + "x = assign;",
                                      "x").ravel()]
    opened = [int(v) - 1 for v in val(srcr + "x = open;",
                                      "x").ravel()]
    assert all(j in opened for j in assign)
    recomputed = sum(f[j] for j in opened) + sum(
        C[i][assign[i]] for i in range(n))
    assert abs(recomputed - cost) < 1e-9
expect_error("o = facilityloc([10 10], [1 9 9; 9 1 9]);")
expect_error("o = facilityloc([-1 10], [1 9; 9 1]);")
print("phase 325 facilityloc: all tests passed")
