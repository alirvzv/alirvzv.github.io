#!/usr/bin/env python3
"""Phase 329 tests: redundalloc vs brute-force enumeration."""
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


def brute(r, c, w, C, W):
    n = len(r)
    best = None
    ranges = [range(1, int(min(C // c[i], W // w[i])) + 1)
              for i in range(n)]
    for x in itertools.product(*ranges):
        if sum(x[i] * c[i] for i in range(n)) > C:
            continue
        if sum(x[i] * w[i] for i in range(n)) > W:
            continue
        rel = 1.0
        for i in range(n):
            rel *= 1 - (1 - r[i]) ** x[i]
        best = rel if best is None else max(best, rel)
    return best


# Hand case: one stage r=0.9, c=3, w=2, C=12, W=12:
# x = min(4, 6) = 4 copies, rel = 1 - 0.1^4 = 0.9999.
src = "[x, rel] = redundalloc(0.9, 3, 2, 12, 12); "
assert list(val(src + "x = x;", "x").ravel()) == [4]
assert abs(float(val(src + "x = rel;", "x")[0, 0]) - 0.9999) < 1e-12
random.seed(329)
for trial in range(4):
    n = 3
    r = [round(random.uniform(0.7, 0.95), 2) for _ in range(n)]
    c = [random.randint(1, 4) for _ in range(n)]
    w = [random.randint(1, 4) for _ in range(n)]
    C, W = 14, 13
    srcr = (f"[x, rel, info] = redundalloc("
            f"[{' '.join(map(str, r))}], "
            f"[{' '.join(map(str, c))}], "
            f"[{' '.join(map(str, w))}], {C}, {W}); ")
    rel = float(val(srcr + "x = rel;", "x")[0, 0])
    assert abs(rel - brute(r, c, w, C, W)) < 1e-12, (trial, r, c, w)
    x = val(srcr + "x = x;", "x").ravel()
    assert all(v >= 1 for v in x)
    assert sum(x[i] * c[i] for i in range(n)) <= C + 1e-9
    assert sum(x[i] * w[i] for i in range(n)) <= W + 1e-9
    sr = val(srcr + "x = info.stageRel;", "x").ravel()
    prod = 1.0
    for v in sr:
        prod *= v
    assert abs(prod - rel) < 1e-12
# Tighter budget never helps.
src_a = "[x, rel] = redundalloc([0.9 0.8], [3 2], [2 3], 20, 20); "
src_b = "[x, rel] = redundalloc([0.9 0.8], [3 2], [2 3], 8, 8); "
assert float(val(src_a + "x = rel;", "x")[0, 0]) >= \
    float(val(src_b + "x = rel;", "x")[0, 0])
expect_error("x = redundalloc([0.9 0.8], [3 2], [2 3], 4, 12);")
expect_error("x = redundalloc([1 0.8], [3 2], [2 3], 12, 12);")
expect_error("x = redundalloc([0.9], [3 2], [2], 12, 12);")
print("phase 329 redundalloc: all tests passed")
