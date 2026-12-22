#!/usr/bin/env python3
"""Phase 473 tests: singlemachine vs brute-force permutations."""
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


def brute(p, d, w):
    best = float("inf")
    for perm in itertools.permutations(range(len(p))):
        t = c = 0.0
        for j in perm:
            t += p[j]
            c += w[j] * max(0.0, t - d[j])
        best = min(best, c)
    return best


def vstr(v):
    return "[" + " ".join(str(x) for x in v) + "]"


# Hand case: p=[3 2], d=[2 10], w=[1 10].  Order 1,2: C=3,5 cost 1.
# Order 2,1: C=2,5 cost 3.  Optimum 1 (EDD also 1, WSPT picks job2
# first since w/p = 5 > 1/3, cost 3).
src = "[c, info] = singlemachine([3 2], [2 10], [1 10]); "
assert num(src + "x = c;") == 1
assert num(src + "x = info.eddCost;") == 1
assert num(src + "x = info.wsptCost;") == 3
assert list(val(src + "x = info.sequence;", "x").ravel()) == [1, 2]
# All on time possible: cost 0.
assert num("[c, i] = singlemachine([2 3], [10 10]); x = c;") == 0
rng = random.Random(473)
for trial in range(10):
    n = 7
    p = [rng.randint(1, 9) for _ in range(n)]
    d = [rng.randint(3, 25) for _ in range(n)]
    w = [rng.randint(1, 5) for _ in range(n)]
    src = f"[c, info] = singlemachine({vstr(p)}, {vstr(d)}, {vstr(w)}); "
    got, want = num(src + "x = c;"), brute(p, d, w)
    assert got == want, (trial, got, want)
    assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
    seq = [int(x) - 1 for x in val(src + "x = info.sequence;", "x").ravel()]
    assert sorted(seq) == list(range(n))
    t = c = 0.0
    for j in seq:
        t += p[j]
        c += w[j] * max(0.0, t - d[j])
    assert c == want
# n=25 heuristic path: feasible, no worse than EDD/WSPT, not optimal-flagged.
n = 25
p = [rng.randint(1, 9) for _ in range(n)]
d = [rng.randint(10, 80) for _ in range(n)]
w = [rng.randint(1, 5) for _ in range(n)]
src = f"[c, info] = singlemachine({vstr(p)}, {vstr(d)}, {vstr(w)}); "
assert num(src + "x = c;") <= num(src + "x = info.eddCost;") + 1e-9
assert num(src + "x = c;") <= num(src + "x = info.wsptCost;") + 1e-9
assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is False
assert num(src + "x = info.lowerBound;") <= num(src + "x = c;") + 1e-9
expect_error("[c, i] = singlemachine([3 -1], [2 10]);")
expect_error("[c, i] = singlemachine([3 1], [2]);")
expect_error("[c, i] = singlemachine([3 1], [2 10], [1 -1]);")
print("phase 473 singlemachine: all tests passed")
