#!/usr/bin/env python3
"""Phase 866 tests: knapsackmd + multiknapsack.

Optima are recomputed here by brute force enumeration, an
independent reference; instances are seeded and deterministic.
"""
import itertools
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


def vec(vals):
    return "[" + " ".join(str(v) for v in vals) + "]"

# Hand case: values [10 9 8], weights [4 4; 4 3; 3 4], caps 7,7.
# Pairs: 1+2=(8,7) no, 1+3=(7,8) no, 2+3=(7,7) value 17.  Best 17.
best, info = run(
    "[best, info] = knapsackmd([10 9 8], [4 4; 4 3; 3 4], [7 7]);",
    "best")
assert float(best[0, 0]) == 17
assert row(info["selection"]) == [0, 1, 1]
assert row(info["loads"]) == [7, 7]
assert field(info, "gap") == 0
# Seeded multidimensional instances vs brute force.
rng = random.Random(866)
for trial in range(6):
    n, d = 12, 3
    values = [rng.randint(1, 30) for _ in range(n)]
    weights = [[rng.randint(1, 12) for _ in range(d)]
               for _ in range(n)]
    caps = [rng.randint(15, 30) for _ in range(d)]
    brute = 0
    for mask in range(1 << n):
        loads = [0] * d
        total = 0
        for i in range(n):
            if mask & (1 << i):
                total += values[i]
                for k in range(d):
                    loads[k] += weights[i][k]
        if all(loads[k] <= caps[k] for k in range(d)):
            brute = max(brute, total)
    wsrc = "[" + "; ".join(" ".join(map(str, r)) for r in weights) + "]"
    src = (f"[best, info] = knapsackmd({vec(values)}, {wsrc}, "
           f"{vec(caps)});")
    best, info = run(src, "best")
    assert float(best[0, 0]) == brute, trial
    sel = row(info["selection"])
    assert sum(sel[i] * values[i] for i in range(n)) == brute
    for k in range(d):
        assert sum(sel[i] * weights[i][k]
                   for i in range(n)) <= caps[k]
# Hand multiple knapsack: values [10 9 8 7], weights [5 4 3 3],
# bins 7 and 6.  Best 27: bin 7 takes 9+8 (weight 7), bin 6
# takes 10 (weight 5); the 7-value item stays out.
best, info = run(
    "[best, info] = multiknapsack([10 9 8 7], [5 4 3 3], [7 6]);",
    "best")
assert float(best[0, 0]) == 27
assign = row(info["assignment"])
assert assign[3] == 0
assert sorted(row(info["binValues"])) == [10, 17]
# Seeded multiple knapsack vs brute force over (m+1)^n choices.
for trial in range(5):
    n, m = 9, 3
    values = [rng.randint(1, 25) for _ in range(n)]
    weights = [rng.randint(1, 10) for _ in range(n)]
    caps = [rng.randint(8, 16) for _ in range(m)]
    brute = 0
    for choice in itertools.product(range(m + 1), repeat=n):
        loads = [0] * m
        total = 0
        for i, b in enumerate(choice):
            if b < m:
                loads[b] += weights[i]
                total += values[i]
        if all(loads[b] <= caps[b] for b in range(m)):
            brute = max(brute, total)
    src = (f"[best, info] = multiknapsack({vec(values)}, "
           f"{vec(weights)}, {vec(caps)});")
    best, info = run(src, "best")
    assert float(best[0, 0]) == brute, trial
    assign = row(info["assignment"])
    loads = [0] * m
    for i, b in enumerate(assign):
        if b:
            loads[int(b) - 1] += weights[i]
    assert all(loads[b] <= caps[b] for b in range(m))
expect_error("[best, info] = knapsackmd([1 2], [1; 2], [1 2]);")
expect_error("[best, info] = knapsackmd([1 -2], [1; 2], [3]);")
expect_error("[best, info] = multiknapsack([1 2], [1], [3]);")
print("phase 866 knapsackmd+multiknapsack: all tests passed")
