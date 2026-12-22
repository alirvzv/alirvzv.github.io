#!/usr/bin/env python3
"""Phase 865 tests: envyfree (EF1) + adjustedwinner.

EF1 is audited independently here from the returned allocation;
adjusted winner values are hand-computed.
"""
import random

from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def row(arr):
    return [float(v) for v in arr[0]]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def audit_ef1(values, alloc):
    agents = len(values)
    items = len(values[0])
    for j in range(items):
        assert sum(alloc[i][j] for i in range(agents)) == 1
    for i in range(agents):
        own = sum(values[i][j] for j in range(items) if alloc[i][j])
        for k in range(agents):
            theirs = [values[i][j] for j in range(items)
                      if alloc[k][j]]
            envy = sum(theirs) - own
            if envy > 1e-9:
                assert envy - max(theirs) <= 1e-9, (i, k)

# Two agents, identical values [10 1]: agent 1 takes item 1,
# agent 2 (the envy source) takes item 2.  EF1, not envy-free.
alloc, info = run("[alloc, info] = envyfree([10 1; 10 1]);", "alloc")
got = [[float(v) for v in r] for r in alloc]
assert got == [[1, 0], [0, 1]]
assert row(info["utilities"]) == [10, 1]
assert field(info, "maxEnvy") == 9
assert field(info, "ef1") == 1
# Disjoint tastes: each gets the item they love, zero envy.
alloc, info = run(
    "[alloc, info] = envyfree([10 1 4; 1 10 4]);", "alloc")
got = [[float(v) for v in r] for r in alloc]
audit_ef1([[10, 1, 4], [1, 10, 4]], got)
assert field(info, "ef1") == 1
assert got[0][0] == 1 and got[1][1] == 1
# Seeded random instances: EF1 audited from scratch each time.
rng = random.Random(865)
for trial in range(8):
    agents, items = 4, 11
    values = [[rng.randint(0, 20) for _ in range(items)]
              for _ in range(agents)]
    src = ("[alloc, info] = envyfree([" + "; ".join(
        " ".join(map(str, r)) for r in values) + "]);")
    alloc, info = run(src, "alloc")
    got = [[float(v) for v in r] for r in alloc]
    audit_ef1(values, got)
    assert field(info, "ef1") == 1
# Adjusted winner, hand example: A [60 40], B [30 70].
# Item 1 to A, item 2 to B: totals 60 vs 70.  Transfer fraction
# x of item 2: 60 + 40x = 70 - 70x -> x = 1/11, both at 700/11.
alloc, info = run(
    "[alloc, info] = adjustedwinner([60 40; 30 70]);", "alloc")
got = [[float(v) for v in r] for r in alloc]
assert got[0][0] == 1 and got[1][0] == 0
assert abs(got[0][1] - 1 / 11) < 1e-12
assert abs(got[1][1] - 10 / 11) < 1e-12
utils = row(info["utilities"])
assert abs(utils[0] - 700 / 11) < 1e-9
assert abs(utils[1] - 700 / 11) < 1e-9
assert field(info, "splitItem") == 2
envy = [[float(v) for v in r] for r in info["envyMatrix"]]
assert envy[0][1] <= 1e-9 and envy[1][0] <= 1e-9
# No transfer needed when initial totals already match, and
# unnormalized points are scaled to 100 per side first.
alloc, info = run(
    "[alloc, info] = adjustedwinner([2 1; 1 2]);", "alloc")
got = [[float(v) for v in r] for r in alloc]
assert got == [[1, 0], [0, 1]]
assert field(info, "splitItem") == 0
utils = row(info["utilities"])
assert abs(utils[0] - 200 / 3) < 1e-9
assert abs(utils[1] - 200 / 3) < 1e-9
expect_error("[alloc, info] = envyfree([1 -1; 2 2]);")
expect_error("[alloc, info] = adjustedwinner([1 2; 3 4; 5 6]);")
expect_error("[alloc, info] = adjustedwinner([0 0; 3 4]);")
print("phase 865 envyfree+adjustedwinner: all tests passed")
