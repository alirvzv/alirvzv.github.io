#!/usr/bin/env python3
"""Phase 843 tests: markovcea.

Oracles: one hand-computed cycle with half-cycle correction and
mid-cycle discounting; geometric-series closed form for the
two-state alive/dead model over a long horizon.
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["totals"][0], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# One cycle, P=[[0.9 0.1],[0 1]], init [1 0]: average occupancy
# [0.95, 0.05]; cost 1000*0.95=950, QALY 0.8*0.95=0.76, both
# discounted by 1.03^-0.5.
totals, info = run("[totals, info] = markovcea([0.9 0.1; 0 1], "
                   "[1000 0], [0.8 0], 1, 0.03);")
factor = 1.03 ** -0.5
assert abs(totals[0] - 950 * factor) < 1e-9
assert abs(totals[1] - 0.76 * factor) < 1e-12
assert abs(field(info, "undiscountedCost") - 950) < 1e-9
assert info["trace"].shape == (2, 2)
assert list(info["finalDist"][0]) == [0.9, 0.1]

# No discount, long horizon: healthy occupancy sums to
# sum (0.9^t + 0.9^(t+1))/2 = 0.95/0.1 = 9.5 cycles, so
# QALY = 0.8*9.5 = 7.6 and cost = 9500.
totals, info = run("[totals, info] = markovcea([0.9 0.1; 0 1], "
                   "[1000 0], [0.8 0], 500, 0);")
assert abs(totals[1] - 7.6) < 1e-6
assert abs(totals[0] - 9500) < 1e-3
assert abs(info["meanCyclesInState"][0][0] - 9.5) < 1e-6
assert abs(info["meanCyclesInState"][0][1] - 490.5) < 1e-6

# Discounting shrinks both totals; a sicker cohort (init in the
# low-utility state) earns fewer QALYs.
base, _ = run("[totals, info] = markovcea([0.9 0.08 0.02; "
              "0 0.85 0.15; 0 0 1], [500 4000 0], [0.9 0.6 0], "
              "40, 0.03);")
nodisc, _ = run("[totals, info] = markovcea([0.9 0.08 0.02; "
                "0 0.85 0.15; 0 0 1], [500 4000 0], [0.9 0.6 0], "
                "40, 0);")
sick, _ = run("[totals, info] = markovcea([0.9 0.08 0.02; "
              "0 0.85 0.15; 0 0 1], [500 4000 0], [0.9 0.6 0], "
              "40, 0.03, [0 1 0]);")
assert base[0] < nodisc[0] and base[1] < nodisc[1]
assert sick[1] < base[1] and sick[0] > base[0]
# Cohort mass conserved in the trace.
_, info = run("[totals, info] = markovcea([0.9 0.08 0.02; "
              "0 0.85 0.15; 0 0 1], [500 4000 0], [0.9 0.6 0], "
              "40, 0.03);")
for row in info["trace"]:
    assert abs(row.sum() - 1) < 1e-9

expect_error("[totals, info] = markovcea([0.9 0.2; 0 1], "
             "[1 0], [1 0], 10);")
expect_error("[totals, info] = markovcea([0.9 0.1; 0 1], "
             "[1 0 0], [1 0], 10);")
expect_error("[totals, info] = markovcea([0.9 0.1; 0 1], "
             "[1 0], [1 0], 0);")
expect_error("[totals, info] = markovcea([0.9 0.1; 0 1], "
             "[1 0], [1 0], 10, 0.03, [0.5 0.6]);")
print("phase 843 markovcea: all tests passed")
