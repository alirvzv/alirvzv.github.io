#!/usr/bin/env python3
"""Phase 477 tests: blockingflow vs brute force with an independent
occupation-interval simulation."""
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


def simulate(P, seq):
    """Job occupies machine m from its start until it can move to
    m+1; it can move only when m+1 is free of the previous job."""
    M = len(P[0])
    depart_prev = [0.0] * M
    cmax = 0.0
    for j in seq:
        depart = [0.0] * M
        ready = depart_prev[0]
        for m in range(M):
            finish = ready + P[j][m]
            if m + 1 < M:
                depart[m] = max(finish, depart_prev[m + 1])
            else:
                depart[m] = finish
            ready = depart[m]
        depart_prev = depart
        cmax = depart[-1]
    return cmax


def brute(P):
    return min(simulate(P, perm)
               for perm in itertools.permutations(range(len(P))))


def mstr(m):
    return "[" + "; ".join(" ".join(str(x) for x in row) for row in m) + "]"


# Hand case P=[2 10; 10 2]: seq 1,2 -> departures (2,12),(12,14) = 14;
# seq 2,1 -> (10,12),(12,22) = 22.  Optimum 14.
src = "[c, info] = blockingflow([2 10; 10 2]); "
assert num(src + "x = c;") == 14
assert list(val(src + "x = info.sequence;", "x").ravel()) == [1, 2]
# Blocking bites: P=[1 8; 8 1; 1 1].  Regular flow shop optimum is
# 12 (seq 1,3,2: M2 finishes 9,10,12... check by brute below); with
# blocking job 3 cannot leave M1 while job1 is on M2 until t=9.
P = [[1, 8], [8, 1], [1, 1]]
src = f"[c, info] = blockingflow({mstr(P)}); "
assert num(src + "x = c;") == brute(P)
rng = random.Random(477)
for trial in range(10):
    J, M = 7, 4
    P = [[rng.randint(1, 9) for _ in range(M)] for _ in range(J)]
    src = f"[c, info] = blockingflow({mstr(P)}); "
    got, want = num(src + "x = c;"), brute(P)
    assert got == want, (trial, got, want)
    assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
    seq = [int(x) - 1 for x in val(src + "x = info.sequence;", "x").ravel()]
    assert simulate(P, seq) == want
    # Occupation intervals on each machine do not overlap.
    st = val(src + "x = info.start;", "x")
    dep = val(src + "x = info.departure;", "x")
    for m in range(M):
        iv = sorted((st[j, m], dep[j, m]) for j in range(J))
        for (_, d1), (s2, _) in zip(iv, iv[1:]):
            assert s2 >= d1 - 1e-9
    assert num(src + "x = info.blockedTotal;") >= 0
expect_error("[c, i] = blockingflow([1 -2; 3 4]);")
expect_error("[c, i] = blockingflow([1 2], [3 4]);")
print("phase 477 blockingflow: all tests passed")
