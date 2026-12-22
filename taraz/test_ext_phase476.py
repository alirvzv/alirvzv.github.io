#!/usr/bin/env python3
"""Phase 476 tests: nowait vs brute force with direct simulation of
the no-wait constraint (machine availability), not the delay matrix."""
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
    """Earliest starts: job runs through without waiting, so its
    start must clear every machine's availability."""
    M = len(P[0])
    avail = [0.0] * M
    cmax = 0.0
    for j in seq:
        prefix = 0.0
        start = 0.0
        for m in range(M):
            start = max(start, avail[m] - prefix)
            prefix += P[j][m]
        prefix = 0.0
        for m in range(M):
            prefix += P[j][m]
            avail[m] = start + prefix
        cmax = max(cmax, start + prefix)
    return cmax


def brute(P):
    return min(simulate(P, perm)
               for perm in itertools.permutations(range(len(P))))


def mstr(m):
    return "[" + "; ".join(" ".join(str(x) for x in row) for row in m) + "]"


# Hand case P=[3 2; 2 4]: seq 1,2: job1 0-3,3-5; job2 starts M1 at
# max(3, 5-2)=3, runs 3-5,5-9 -> 9.  Seq 2,1: job2 0-2,2-6; job1
# starts max(2,6-3)=3, 3-6,6-8 -> 8.  Optimum 8 (regular flow shop
# would give 7 for seq 1,2: no-wait costs 1).
src = "[c, info] = nowait([3 2; 2 4]); "
assert num(src + "x = c;") == 8
assert list(val(src + "x = info.sequence;", "x").ravel()) == [2, 1]
assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
rng = random.Random(476)
for trial in range(10):
    J, M = 7, 4
    P = [[rng.randint(1, 9) for _ in range(M)] for _ in range(J)]
    src = f"[c, info] = nowait({mstr(P)}); "
    got, want = num(src + "x = c;"), brute(P)
    assert got == want, (trial, got, want)
    seq = [int(x) - 1 for x in val(src + "x = info.sequence;", "x").ravel()]
    assert simulate(P, seq) == want
    # No-wait: start on machine m+1 = start on m + P[j][m].
    st = val(src + "x = info.start;", "x")
    for j in range(J):
        for m in range(M - 1):
            assert abs(st[j, m + 1] - st[j, m] - P[j][m]) < 1e-9
expect_error("[c, i] = nowait([1 -2; 3 4]);")
expect_error("[c, i] = nowait([1 2], [3 4]);")
print("phase 476 nowait: all tests passed")
