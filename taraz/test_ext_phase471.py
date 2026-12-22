#!/usr/bin/env python3
"""Phase 471 tests: jobshop2. Brute-force enumeration of all
precedence-feasible operation orderings (independent simulation)."""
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


def brute(route, proc, setup, trans):
    J, K = len(route), len(route[0])
    M = max(max(r) for r in route)
    best = float("inf")
    ops = [(j, k) for j in range(J) for k in range(K)]
    for perm in itertools.permutations(ops):
        pos = {op: i for i, op in enumerate(perm)}
        if any(pos[(j, k)] > pos[(j, k + 1)]
               for j in range(J) for k in range(K - 1)):
            continue
        ready = [0.0] * J
        avail = [0.0] * M
        last = [0] * M
        cmax = 0.0
        for j, k in perm:
            m = route[j][k] - 1
            st = max(ready[j], avail[m] + setup[last[m]][j])
            fin = st + proc[j][k]
            avail[m] = fin
            last[m] = j + 1
            if k + 1 < K:
                ready[j] = fin + trans[m][route[j][k + 1] - 1]
            else:
                ready[j] = fin
                cmax = max(cmax, fin)
        best = min(best, cmax)
    return best


def mstr(m):
    return "[" + "; ".join(" ".join(str(x) for x in row) for row in m) + "]"


# Hand case: setup 2 + proc 3 + transport 4 (machine-2 setup 2 runs
# during transport) + proc 5 = 14; setupTotal counts both setups.
src = ("[c, info] = jobshop2([1 2], [3 5], [2; 0], [0 4; 4 0]); ")
assert num(src + "x = c;") == 14
assert num(src + "x = info.transportTotal;") == 4
assert num(src + "x = info.setupTotal;") == 4
# Two jobs one machine: order 2,1 costs 0+5 + setup(2->1)=1 + 4 = 10;
# order 1,2 costs 0+4 + 9 + 5 = 18.  Optimum 10.
src = "[c, info] = jobshop2([1; 1], [4; 5], [0 0; 0 9; 1 0]); "
assert num(src + "x = c;") == 10
assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
# Random small instances vs full enumeration.
rng = random.Random(471)
for trial in range(6):
    J, K, M = 3, 3, 3
    route = [rng.sample(range(1, M + 1), K) for _ in range(J)]
    proc = [[rng.randint(1, 6) for _ in range(K)] for _ in range(J)]
    setup = [[rng.randint(0, 3) for _ in range(J)]
             for _ in range(J + 1)]
    trans = [[0 if a == b else rng.randint(0, 3) for b in range(M)]
             for a in range(M)]
    src = (f"[c, info] = jobshop2({mstr(route)}, {mstr(proc)}, "
           f"{mstr(setup)}, {mstr(trans)}); ")
    got = num(src + "x = c;")
    want = brute(route, proc, setup, trans)
    assert got == want, (trial, got, want)
    assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
    assert num(src + "x = info.lowerBound;") <= want + 1e-9
    # Returned schedule respects precedence + transport and machine
    # capacity (no overlap on a machine).
    st = val(src + "x = info.start;", "x")
    fi = val(src + "x = info.finish;", "x")
    for j in range(J):
        for k in range(K):
            assert abs(fi[j, k] - st[j, k] - proc[j][k]) < 1e-9
            if k + 1 < K:
                assert st[j, k + 1] >= fi[j, k] + \
                    trans[route[j][k] - 1][route[j][k + 1] - 1] - 1e-9
    for m in range(1, M + 1):
        iv = sorted((st[j, k], fi[j, k]) for j in range(J)
                    for k in range(K) if route[j][k] == m)
        for (_, f1), (s2, _) in zip(iv, iv[1:]):
            assert s2 >= f1 - 1e-9
expect_error("[c, i] = jobshop2([1 2], [3 5], [1 1]);")       # setup size
expect_error("[c, i] = jobshop2([1 2], [3 -5]);")            # negative
expect_error("[c, i] = jobshop2([0 2], [3 5]);")             # machine 0
expect_error("[c, i] = jobshop2([1 2], [3 5], [0;0], [0 1]);")  # trans
print("phase 471 jobshop2: all tests passed")
