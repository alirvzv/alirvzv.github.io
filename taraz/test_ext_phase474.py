#!/usr/bin/env python3
"""Phase 474 tests: parallelmachine vs brute-force assignments."""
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
    best = float("inf")
    for asg in itertools.product(range(M), repeat=J):
        if any(P[j][asg[j]] == float("inf") for j in range(J)):
            continue
        loads = [0.0] * M
        for j in range(J):
            loads[asg[j]] += P[j][asg[j]]
        best = min(best, max(loads))
    return best


def mstr(m):
    return "[" + "; ".join(
        " ".join("Inf" if x == float("inf") else str(x) for x in row)
        for row in m) + "]"


# Hand case: jobs [4 6; 3 2; 5 5; 2 7].  Assign 1,4 -> M1 (4+2=6),
# 2,3 -> M2 (2+5=7): cmax 7 = LB ceil(max(4, 13/2)) = 7, optimal.
src = "[c, info] = parallelmachine([4 6; 3 2; 5 5; 2 7]); "
assert num(src + "x = c;") == 7
assert num(src + "x = info.lowerBound;") == 7
assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
# Identical machines = partition: [3 3; 3 3; 4 4; 4 4] -> 7+7.
assert num("[c, i] = parallelmachine([3 3; 3 3; 4 4; 4 4]); x = c;") == 7
# Eligibility: job1 only M1 (10), job2 only M2 (1) -> cmax 10.
assert num("[c, i] = parallelmachine([10 Inf; Inf 1]); x = c;") == 10
rng = random.Random(474)
for trial in range(10):
    J, M = 8, 3
    P = [[rng.randint(1, 12) if rng.random() > 0.2 else float("inf")
          for _ in range(M)] for _ in range(J)]
    for j in range(J):
        if all(x == float("inf") for x in P[j]):
            P[j][0] = rng.randint(1, 12)
    src = f"[c, info] = parallelmachine({mstr(P)}); "
    got, want = num(src + "x = c;"), brute(P)
    assert got == want, (trial, got, want)
    assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
    asg = [int(x) - 1 for x in
           val(src + "x = info.assignment;", "x").ravel()]
    loads = [0.0] * M
    for j in range(J):
        assert P[j][asg[j]] != float("inf")
        loads[asg[j]] += P[j][asg[j]]
    assert max(loads) == want
expect_error("[c, i] = parallelmachine([Inf Inf; 1 2]);")
expect_error("[c, i] = parallelmachine([1 -2; 3 4]);")
print("phase 474 parallelmachine: all tests passed")
