#!/usr/bin/env python3
"""Phase 472 tests: openshop. Brute force over all operation orders."""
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


def brute(P):
    J, M = len(P), len(P[0])
    ops = [(j, m) for j in range(J) for m in range(M)]
    best = float("inf")
    for perm in itertools.permutations(ops):
        ready = [0.0] * J
        avail = [0.0] * M
        for j, m in perm:
            fin = max(ready[j], avail[m]) + P[j][m]
            ready[j] = avail[m] = fin
        best = min(best, max(ready))
    return best


def mstr(m):
    return "[" + "; ".join(" ".join(str(x) for x in row) for row in m) + "]"


# LB-tight hand case: row sums 5,6,4; col sums 6,9 -> LB 9.
# Schedule: M2: job2 0-4, job3 4-7, job1 7-9; M1: job1 0-3,
# job3 3-4, job2 4-6 -> cmax 9 = LB, certified optimal.
src = "[c, info] = openshop([3 2; 2 4; 1 3]); "
assert num(src + "x = c;") == 9
assert num(src + "x = info.lowerBound;") == 9
assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
# Single job / single machine degenerates.
assert num("[c, i] = openshop([5]); x = c;") == 5
assert num("[c, i] = openshop([2; 3; 4]); x = c;") == 9
rng = random.Random(472)
for trial in range(8):
    J, M = 3, 3
    P = [[rng.randint(1, 7) for _ in range(M)] for _ in range(J)]
    src = f"[c, info] = openshop({mstr(P)}); "
    got, want = num(src + "x = c;"), brute(P)
    assert got == want, (trial, P, got, want)
    assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
    st = val(src + "x = info.start;", "x")
    fi = val(src + "x = info.finish;", "x")
    for j in range(J):  # job never on two machines at once
        iv = sorted((st[j, m], fi[j, m]) for m in range(M))
        for (_, f1), (s2, _) in zip(iv, iv[1:]):
            assert s2 >= f1 - 1e-9
    for m in range(M):  # machine never double-booked
        iv = sorted((st[j, m], fi[j, m]) for j in range(J))
        for (_, f1), (s2, _) in zip(iv, iv[1:]):
            assert s2 >= f1 - 1e-9
expect_error("[c, i] = openshop([1 -2; 3 4]);")
expect_error("[c, i] = openshop([1 2], [3 4]);")
print("phase 472 openshop: all tests passed")
