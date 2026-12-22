#!/usr/bin/env python3
"""Phase 478 tests: reentrant vs brute-force operation orderings."""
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


def brute(proc, route):
    """Exhaustive DFS over eligible next operations (no pruning)."""
    J, K = len(proc), len(route)
    M = max(route) + 1
    best = [float("inf")]

    def rec(prog, ready, avail):
        if all(prog[j] == K for j in range(J)):
            best[0] = min(best[0], max(ready))
            return
        for j in range(J):
            if prog[j] >= K:
                continue
            k = prog[j]
            fin = max(ready[j], avail[route[k]]) + proc[j][k]
            prog[j] += 1
            old_r, old_a = ready[j], avail[route[k]]
            ready[j] = avail[route[k]] = fin
            rec(prog, ready, avail)
            ready[j], avail[route[k]] = old_r, old_a
            prog[j] -= 1

    rec([0] * J, [0.0] * J, [0.0] * M)
    return best[0]


def mstr(m):
    return "[" + "; ".join(" ".join(str(x) for x in row) for row in m) + "]"


# One job: sum over layers.  One machine: everything serial.
assert num("[c, i] = reentrant([3 2], 3); x = c;") == 15
assert num("[c, i] = reentrant([3; 4], 2); x = c;") == 14
# layers=1 is the plain 2-machine flow shop: P=[3 2;2 4] -> seq 1,2
# gives max(3+2, ...) = 3,5 / 5,9 -> 9; seq 2,1 -> 2,6 / 6,8 -> 8?
# M1: job2 0-2, job1 2-5; M2: job2 2-6, job1 6-8 = 8.  Optimum 8.
assert num("[c, i] = reentrant([3 2; 2 4], 1); x = c;") == 8
rng = random.Random(478)
for trial in range(6):
    J, M, L = 3, 2, 2
    P = [[rng.randint(1, 6) for _ in range(M)] for _ in range(J)]
    proc = [row * L for row in P]
    route = list(range(M)) * L
    src = f"[c, info] = reentrant({mstr(P)}, {L}); "
    got, want = num(src + "x = c;"), brute(proc, route)
    assert got == want, (trial, got, want)
    assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
    assert list(val(src + "x = info.pattern;", "x").ravel()) == \
        [1, 2, 1, 2]
# Pattern form: route 1,2,1 with per-operation times.
P = [[3, 2, 1], [2, 4, 2]]
src = f"[c, info] = reentrant({mstr(P)}, [1 2 1]); "
assert num(src + "x = c;") == brute(P, [0, 1, 0])
expect_error("[c, i] = reentrant([3 2], 0);")
expect_error("[c, i] = reentrant([3 2], [1 2 1]);")
expect_error("[c, i] = reentrant([3 -2], 2);")
print("phase 478 reentrant: all tests passed")
