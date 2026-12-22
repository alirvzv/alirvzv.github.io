#!/usr/bin/env python3
"""Phase 475 tests: batchsched vs brute-force set partitions."""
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


def brute(p, size, cap, fam):
    n = len(p)
    best = float("inf")

    def rec(j, batches):
        nonlocal best
        if j == n:
            best = min(best, sum(max(p[x] for x in b) for b in batches))
            return
        for b in batches:
            if fam[j] == fam[b[0]] and \
                    sum(size[x] for x in b) + size[j] <= cap:
                b.append(j)
                rec(j + 1, batches)
                b.pop()
        batches.append([j])
        rec(j + 1, batches)
        batches.pop()

    rec(0, [])
    return best


def vstr(v):
    return "[" + " ".join(str(x) for x in v) + "]"


# Hand case: p=[6 5 4 3], sizes 2, cap 4 (2 per batch).  Pair 6 with
# 5 and 4 with 3 -> 6+4=10; pair 6,3 and 5,4 -> 6+5=11.  Optimum 10.
src = "[c, info] = batchsched([6 5 4 3], [2 2 2 2], 4); "
assert num(src + "x = c;") == 10
assert num(src + "x = info.nBatches;") == 2
assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
# All fit in one batch: cmax = max p.
assert num("[c, i] = batchsched([3 9 4], [1 1 1], 10); x = c;") == 9
# Families force separation: two families, cap huge -> 5 + 7.
src = "[c, info] = batchsched([5 3 7 2], [1 1 1 1], 10, [1 1 2 2]); "
assert num(src + "x = c;") == 12
rng = random.Random(475)
for trial in range(10):
    n = 9
    p = [rng.randint(1, 12) for _ in range(n)]
    size = [rng.randint(1, 4) for _ in range(n)]
    cap = 7
    fam = [rng.randint(1, 2) for _ in range(n)]
    src = (f"[c, info] = batchsched({vstr(p)}, {vstr(size)}, {cap}, "
           f"{vstr(fam)}); ")
    got, want = num(src + "x = c;"), brute(p, size, cap, fam)
    assert got == want, (trial, got, want)
    assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
    bid = [int(x) for x in val(src + "x = info.batchId;", "x").ravel()]
    batches = {}
    for j, b in enumerate(bid):
        batches.setdefault(b, []).append(j)
    assert sum(max(p[j] for j in b) for b in batches.values()) == want
    for b in batches.values():
        assert sum(size[j] for j in b) <= cap
        assert len({fam[j] for j in b}) == 1
expect_error("[c, i] = batchsched([3 4], [5 1], 4);")   # oversize job
expect_error("[c, i] = batchsched([3 4], [1 1], 0);")   # capacity 0
expect_error("[c, i] = batchsched([3 4], [1], 4);")     # size mismatch
print("phase 475 batchsched: all tests passed")
