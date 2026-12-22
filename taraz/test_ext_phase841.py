#!/usr/bin/env python3
"""Phase 841 tests: vaccinopt.

Oracle: brute-force enumeration of every allocation for a small
case must match the greedy optimum's benefit; priority must flow
to the high-risk group first.
"""
import itertools
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["alloc"][0], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def benefit(pop, risk, eff, x):
    return pop * risk * (1 - math.exp(-eff * x / pop))


# Brute force: pops [10 20 30], risks [.01 .05 .2], 12 doses.
pops = [10, 20, 30]
risks = [0.01, 0.05, 0.2]
best = -1
for alloc in itertools.product(range(13), repeat=3):
    if sum(alloc) != 12:
        continue
    val = sum(benefit(pops[i], risks[i], 0.9, alloc[i])
              for i in range(3))
    best = max(best, val)
alloc, info = run("[alloc, info] = vaccinopt([10 20 30], "
                  "[0.01 0.05 0.2], 12, 0.9);")
assert sum(alloc) == 12
assert abs(field(info, "deathsAverted") - best) < 1e-12
assert alloc[2] >= alloc[1] >= alloc[0]

# Identical groups split doses (nearly) evenly.
alloc, info = run("[alloc, info] = vaccinopt([1000 1000], "
                  "[0.01 0.01], 100, 0.9);")
assert abs(alloc[0] - alloc[1]) <= 1
assert sum(alloc) == 100

# More doses than people: everyone covered, rest unallocated.
alloc, info = run("[alloc, info] = vaccinopt([10 20], "
                  "[0.1 0.1], 100, 0.9);")
assert list(alloc) == [10.0, 20.0]
assert field(info, "unallocated") == 70
assert list(info["coverage"][0]) == [1.0, 1.0]

# Zero doses: nothing averted.
alloc, info = run("[alloc, info] = vaccinopt([100 100], "
                  "[0.1 0.2], 0);")
assert list(alloc) == [0.0, 0.0]
assert field(info, "deathsAverted") == 0

# Benefit formula check on one group: pop 1000, risk 0.1,
# eff 1, 1000 doses -> 100*(1-e^-1) = 63.21.
alloc, info = run("[alloc, info] = vaccinopt([1000], [0.1], "
                  "1000, 1);")
assert abs(field(info, "deathsAverted")
           - 100 * (1 - math.exp(-1))) < 1e-9

expect_error("[alloc, info] = vaccinopt([100 100], [0.1], 10);")
expect_error("[alloc, info] = vaccinopt([100], [1.5], 10);")
expect_error("[alloc, info] = vaccinopt([100], [0.1], -5);")
expect_error("[alloc, info] = vaccinopt([100], [0.1], 10, 0);")
print("phase 841 vaccinopt: all tests passed")
