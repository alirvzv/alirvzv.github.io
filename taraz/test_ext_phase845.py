#!/usr/bin/env python3
"""Phase 845 tests: lifetable.

Oracles: a two-group hand computation, and constant hazard
mx=0.01 at every age giving e0 close to 1/0.01=100 (the discrete
table lands just under, by the half-year ax convention).
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["table"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Width 1, mx = [0.1, 0.5]: q0 = 0.1/1.05 = 0.095238,
# l = [100000, 90476.19], L0 = 95238.10, L1 = 90476.19/0.5,
# e0 = (95238.10 + 180952.38)/100000 = 2.7619.
table, info = run("[table, info] = lifetable([100 500], "
                  "[1000 1000], 1);")
assert table.shape == (2, 8)
assert abs(table[0, 1] - 0.1) < 1e-12
assert abs(table[0, 2] - 0.1 / 1.05) < 1e-12
assert abs(table[1, 3] - 100000 * (1 - 0.1 / 1.05)) < 1e-6
assert table[1, 2] == 1
assert abs(field(info, "lifeExpectancy") - 2.76190475) < 1e-6
assert abs(field(info, "infantMortality")
           - 1000 * 0.1 / 1.05) < 1e-9
# ex in the open interval is 1/mx = 2.
assert abs(table[1, 7] - 2) < 1e-12

# Constant hazard 0.01, 120 one-year groups: with ax = w/2 the
# discrete table reproduces e0 = 1/0.01 = 100 exactly.
deaths = " ".join(["100"] * 120)
pops = " ".join(["10000"] * 120)
table, info = run(f"[table, info] = lifetable([{deaths}], "
                  f"[{pops}], 1);")
assert abs(field(info, "lifeExpectancy") - 100) < 0.01
# Median survival under constant hazard: ln2/0.01 = 69.3.
assert abs(field(info, "medianSurvival") - math.log(2) / 0.01) < 1
# lx is non-increasing, dx sums to the radix.
lx = table[:, 3]
assert all(lx[i] >= lx[i + 1] for i in range(len(lx) - 1))
assert abs(table[:, 4].sum() - 100000) < 1e-6

# Variable widths: ages accumulate.
table, info = run("[table, info] = lifetable([50 5 8 30 120 "
                  "400], [10000 40000 38000 30000 20000 8000], "
                  "[1 4 15 20 20 1]);")
assert list(table[:, 0]) == [0.0, 1.0, 5.0, 20.0, 40.0, 60.0]
assert 40 < field(info, "lifeExpectancy") < 80

expect_error("[table, info] = lifetable([10 0], [1000 1000]);")
expect_error("[table, info] = lifetable([10 20], [1000]);")
expect_error("[table, info] = lifetable([10], [1000]);")
expect_error("[table, info] = lifetable([-1 20], [1000 1000]);")
print("phase 845 lifetable: all tests passed")
