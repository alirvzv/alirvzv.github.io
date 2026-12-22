#!/usr/bin/env python3
"""Phase 481 tests: nurserostering vs brute-force roster enumeration."""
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


def brute(demand, pref, max_consec, max_shifts):
    D, S = len(demand), len(demand[0])
    N = len(pref)
    best = float("inf")
    for flat in itertools.product(range(S + 1), repeat=N * D):
        roster = [flat[n * D:(n + 1) * D] for n in range(N)]
        ok = True
        for d in range(D):
            for s in range(S):
                if sum(1 for n in range(N)
                       if roster[n][d] == s + 1) != demand[d][s]:
                    ok = False
        if not ok:
            continue
        cost = 0.0
        for n in range(N):
            run = 0
            for d in range(D):
                if roster[n][d] > 0:
                    if pref[n][d] == float("inf"):
                        ok = False
                    cost += pref[n][d]
                    run += 1
                    if run > max_consec:
                        ok = False
                else:
                    run = 0
                if S >= 2 and d + 1 < D and roster[n][d] == S \
                        and roster[n][d + 1] == 1:
                    ok = False
            if sum(1 for d in range(D) if roster[n][d] > 0) \
                    > max_shifts:
                ok = False
        if ok:
            best = min(best, cost)
    return best


def mstr(m):
    return "[" + "; ".join(
        " ".join("Inf" if x == float("inf") else str(x) for x in row)
        for row in m) + "]"


# Hand case: 2 nurses, 2 days, 1 shift/day needed, pref makes nurse1
# free day1 and nurse2 free day2 -> cost 0.
src = ("[r, info] = nurserostering([1; 1], [0 5; 5 0]); ")
assert num(src + "x = info.cost;") == 0
assert bool(val(src + "x = info.feasible;", "x")[0, 0]) is True
# Infeasible: demand 3 nurses, only 2 exist.
src = "[r, info] = nurserostering([3], [0; 0]); "
assert bool(val(src + "x = info.feasible;", "x")[0, 0]) is False
# Night->morning ban: 1 nurse, demand night day1 and morning day2
# with 2 shifts cannot be covered by the single nurse -> infeasible.
src = "[r, info] = nurserostering([0 1; 1 0], [0 0]); "
assert bool(val(src + "x = info.feasible;", "x")[0, 0]) is False
rng = random.Random(481)
for trial in range(6):
    N, D, S = 3, 3, 2
    demand = [[1, 1] for _ in range(D)]
    pref = [[rng.randint(0, 3) if rng.random() > 0.15
             else float("inf") for _ in range(D)] for _ in range(N)]
    max_consec, max_shifts = 2, 3
    src = (f"[r, info] = nurserostering({mstr(demand)}, {mstr(pref)}, "
           f"{max_consec}, {max_shifts}); ")
    want = brute(demand, pref, max_consec, max_shifts)
    feasible = bool(val(src + "x = info.feasible;", "x")[0, 0])
    if want == float("inf"):
        assert not feasible, (trial, pref)
        continue
    assert feasible
    assert num(src + "x = info.cost;") == want, (trial, pref, want)
    assert num(src + "x = info.violations;") == 0
    roster = val(src + "x = r;", "x")
    for d in range(D):
        for s in range(S):
            assert sum(1 for n in range(N)
                       if roster[n, d] == s + 1) == demand[d][s]
expect_error("[r, i] = nurserostering([1 1], [0 0 0]);")
expect_error("[r, i] = nurserostering([1 -1], [0; 0]);")
print("phase 481 nurserostering: all tests passed")
