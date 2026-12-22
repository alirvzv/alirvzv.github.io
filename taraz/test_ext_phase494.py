#!/usr/bin/env python3
"""Phase 494 tests: crossdock. Brute-force optimum as reference."""
import itertools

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

# Help example, brute-forced over all 4! door assignments.
flow = [[10, 1], [1, 10]]
pos = [0, 10, 20, 30]
best = min(
    sum(flow[i][j] * abs(pos[perm[i]] - pos[perm[2 + j]])
        for i in range(2) for j in range(2))
    for perm in itertools.permutations(range(4)))
src = "[a, cost, info] = crossdock([10 1; 1 10], [0 10 20 30]); "
assert abs(num(src + "x = cost;") - best) < 1e-9
# Identity assignment: in doors 1,2 out doors 3,4:
# 10*20 + 1*30 + 1*10 + 10*20 = 440.
assert abs(num(src + "x = info.identityCost;") - 440) < 1e-12
ain = val(src + "x = a;", "x").ravel()
aout = val(src + "x = info.assignOut;", "x").ravel()
assert sorted(list(ain) + list(aout)) == [1, 2, 3, 4]
# Returned assignment really costs the reported cost.
recomputed = sum(flow[i][j] * abs(pos[int(ain[i]) - 1]
                                  - pos[int(aout[j]) - 1])
                 for i in range(2) for j in range(2))
assert abs(recomputed - num(src + "x = cost;")) < 1e-9
# A 3x3 instance: local search must not lose to identity, and the
# assignment must be a permutation of the six doors.
src = ("[a, cost, info] = crossdock([5 1 0; 0 7 2; 3 0 6], "
       "[0 5 12 20 27 35]); ")
assert num(src + "x = cost;") <= num(src + "x = info.identityCost;") + 1e-9
ain = val(src + "x = a;", "x").ravel()
aout = val(src + "x = info.assignOut;", "x").ravel()
assert sorted(list(ain) + list(aout)) == [1, 2, 3, 4, 5, 6]
expect_error("[a] = crossdock([10 1; 1 10], [0 10 20]);")
expect_error("[a] = crossdock([10 -1; 1 10], [0 10 20 30]);")
print("phase 494 crossdock: all tests passed")
