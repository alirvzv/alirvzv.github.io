#!/usr/bin/env python3
"""Phase 479 tests: maintenancewindow vs brute-force permutations
with an independent window simulation."""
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


def simulate(p, d, w, windows, seq):
    t = cost = 0.0
    for j in seq:
        start = t
        changed = True
        while changed:
            changed = False
            for s, e in windows:
                if start < e and start + p[j] > s:
                    start = e
                    changed = True
        t = start + p[j]
        cost += w[j] * max(0.0, t - d[j])
    return cost


def brute(p, d, w, windows):
    return min(simulate(p, d, w, windows, perm)
               for perm in itertools.permutations(range(len(p))))


def vstr(v):
    return "[" + " ".join(str(x) for x in v) + "]"


def mstr(m):
    return "[" + "; ".join(" ".join(str(x) for x in row) for row in m) + "]"


# Hand case: window [4,7].  p=[3 2 4], d=[6 5 12], w=[2 1 1].
# Seq 2,1,3: job2 0-2, job1 would run 2-5 crossing window -> 7-10
# (tard 4*2=8), job3 10-14 (tard 2) = 10.  Seq 1,3,2: job1 0-3,
# job3 pushed to 7-11, job2 11-13 (tard 8) = 8.  Seq 2,3,1: 0-2,
# job3 pushed 7-11, job1 11-14 (tard 8*2=16).  Seq 1,2,3: job1 0-3,
# job2 pushed 7-9 (tard 4), job3 9-13 (tard 1) = 5.  Optimum 5.
src = ("[c, info] = maintenancewindow([3 2 4], [6 5 12], [2 1 1], "
       "[4 7]); ")
assert num(src + "x = c;") == 5
assert num(src + "x = c;") == brute([3, 2, 4], [6, 5, 12], [2, 1, 1],
                                     [(4, 7)])
assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
# No windows: reduces to plain weighted tardiness.
assert num("[c, i] = maintenancewindow([3 2], [2 10], [1 10]); "
           "x = c;") == 1
# Overlapping windows merge: [2 5; 4 8] acts as [2 8]; one job p=3
# cannot fit before 2, runs 8-11, d=20 cost 0, idle 8.
src = "[c, info] = maintenancewindow([3], [20], [1], [2 5; 4 8]); "
assert num(src + "x = c;") == 0
assert num(src + "x = info.maintenanceIdle;") == 8
assert num(src + "x = info.completion;") == 11
rng = random.Random(479)
for trial in range(10):
    n = 7
    p = [rng.randint(1, 6) for _ in range(n)]
    d = [rng.randint(4, 30) for _ in range(n)]
    w = [rng.randint(1, 4) for _ in range(n)]
    windows = [(6, 9), (15, 17)]
    src = (f"[c, info] = maintenancewindow({vstr(p)}, {vstr(d)}, "
           f"{vstr(w)}, {mstr(windows)}); ")
    got, want = num(src + "x = c;"), brute(p, d, w, windows)
    assert got == want, (trial, got, want)
    assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
    seq = [int(x) - 1 for x in val(src + "x = info.sequence;", "x").ravel()]
    assert simulate(p, d, w, windows, seq) == want
    st = val(src + "x = info.start;", "x").ravel()
    fi = val(src + "x = info.completion;", "x").ravel()
    for t, j in enumerate(seq):  # no job crosses a window
        for s, e in windows:
            assert fi[t] <= s + 1e-9 or st[t] >= e - 1e-9
expect_error("[c, i] = maintenancewindow([3], [5], [1], [7 4]);")
expect_error("[c, i] = maintenancewindow([3], [5], [1], [1 2 3]);")
expect_error("[c, i] = maintenancewindow([-3], [5], [1]);")
print("phase 479 maintenancewindow: all tests passed")
