#!/usr/bin/env python3
"""Phase 482 tests: examtimetabling vs brute-force assignments."""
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


def brute(C, P, size, capacity):
    E = len(C)
    best = float("inf")
    for assign in itertools.product(range(P), repeat=E):
        if any(C[i][j] > 0 and assign[i] == assign[j]
               for i in range(E) for j in range(i + 1, E)):
            continue
        if any(sum(size[e] for e in range(E) if assign[e] == t)
               > capacity for t in range(P)):
            continue
        cost = sum(C[i][j] / 2.0 ** (abs(assign[i] - assign[j]) - 1)
                   for i in range(E) for j in range(i + 1, E)
                   if C[i][j] > 0)
        best = min(best, cost)
    return best


def mstr(m):
    return "[" + "; ".join(" ".join(str(x) for x in row) for row in m) + "]"


def vstr(v):
    return "[" + " ".join(str(x) for x in v) + "]"


# Hand case: triangle conflicts 5,3,4 in 3 periods.  Put the pair
# with conflict 5 at distance 2 (periods 1,3), the third in period 2:
# cost = 5/2 + 3 + 4 = 9.5.  Any other arrangement puts a heavier
# pair adjacent: >= 5 + 3/2 + 4 = 10.5 or 5+3+4/2=10.
src = "[a, info] = examtimetabling([0 5 3; 5 0 4; 3 4 0], 3); "
assert abs(num(src + "x = info.cost;") - 9.5) < 1e-9
# Infeasible: triangle in 2 periods.
src = "[a, info] = examtimetabling([0 1 1; 1 0 1; 1 1 0], 2); "
assert bool(val(src + "x = info.feasible;", "x")[0, 0]) is False
rng = random.Random(482)
for trial in range(8):
    E, P = 6, 3
    C = [[0] * E for _ in range(E)]
    for i in range(E):
        for j in range(i + 1, E):
            v = rng.choice([0, 0, 1, 2, 5])
            C[i][j] = C[j][i] = v
    size = [rng.randint(10, 40) for _ in range(E)]
    capacity = 70
    src = (f"[a, info] = examtimetabling({mstr(C)}, {P}, "
           f"{vstr(size)}, {capacity}); ")
    want = brute(C, P, size, capacity)
    feasible = bool(val(src + "x = info.feasible;", "x")[0, 0])
    if want == float("inf"):
        assert not feasible, trial
        continue
    assert feasible
    assert abs(num(src + "x = info.cost;") - want) < 1e-9, \
        (trial, want)
    assert num(src + "x = info.violations;") == 0
    assign = [int(x) for x in val(src + "x = a;", "x").ravel()]
    assert all(1 <= t <= P for t in assign)
    for t in range(1, P + 1):
        assert sum(size[e] for e in range(E)
                   if assign[e] == t) <= capacity
expect_error("[a, i] = examtimetabling([0 1; 2 0], 2);")  # asymmetric
expect_error("[a, i] = examtimetabling([1 0; 0 0], 2);")  # diag
expect_error("[a, i] = examtimetabling([0 1; 1 0], 0);")
print("phase 482 examtimetabling: all tests passed")
