#!/usr/bin/env python3
"""Phase 317 tests: flowshopexact vs brute-force enumeration."""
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


def brute(P):
    n, m = len(P), len(P[0])
    best = None
    for perm in itertools.permutations(range(n)):
        C = [0.0] * m
        for j in perm:
            C[0] += P[j][0]
            for k in range(1, m):
                C[k] = max(C[k], C[k - 1]) + P[j][k]
        best = C[-1] if best is None else min(best, C[-1])
    return best


def matlab(P):
    return "[" + "; ".join(" ".join(str(x) for x in row)
                            for row in P) + "]"


random.seed(317)
for trial in range(6):
    n = 5 + trial % 3          # 5..7 jobs, brute force feasible
    m = 2 + trial % 3
    P = [[random.randint(1, 9) for _ in range(m)] for _ in range(n)]
    src = f"[seq, cmax, info] = flowshopexact({matlab(P)}); "
    cmax = float(val(src + "x = cmax;", "x")[0, 0])
    assert abs(cmax - brute(P)) < 1e-9, (trial, cmax, brute(P))
    seq = [int(v) for v in val(src + "x = seq;", "x").ravel()]
    assert sorted(seq) == list(range(1, n + 1))
    lb = float(val(src + "x = info.lowerBound;", "x")[0, 0])
    neh = float(val(src + "x = info.nehCmax;", "x")[0, 0])
    assert lb <= cmax + 1e-9 <= neh + 1e-9
    comp = val(src + "x = info.completion;", "x")
    assert abs(comp[-1, -1] - cmax) < 1e-9
# Two-machine Johnson case by hand: jobs (3,1),(1,3),(2,2):
# Johnson order 2,3,1 -> completions M2: 3,5,7? M1:1,3,6;
# M2: max(0,1)+3=4, max(4,3)+2=6, max(6,6)+1=7.
src = "[seq, cmax] = flowshopexact([3 1; 1 3; 2 2]); "
assert float(val(src + "x = cmax;", "x")[0, 0]) == 7
# Single job: cmax = row sum.
assert float(val("[s, c] = flowshopexact([2 3 4]); x = c;",
                 "x")[0, 0]) == 9
expect_error("seq = flowshopexact([1 -2; 3 4]);")
expect_error("seq = flowshopexact(ones(15, 2));")
print("phase 317 flowshopexact: all tests passed")
