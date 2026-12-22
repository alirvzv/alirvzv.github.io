#!/usr/bin/env python3
"""Phase 810 tests: emissionstrading.

Hand case: baselines 100/100, MAC = q and 2q, cap 150 needs 50
abatement; price p gives q = [p, p/2], so p = 100/3 and
q = [100/3, 50/3].  Costs 5000/9 and 2500/9; proportional
command-and-control costs 937.5.
"""
from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


q, info = run(
    "[q, info] = emissionstrading([100 100], [0 1; 0 2], 150);",
    "q")
assert abs(q[0, 0] - 100 / 3) < 1e-9
assert abs(q[1, 0] - 50 / 3) < 1e-9
assert abs(field(info, "permitPrice") - 100 / 3) < 1e-9
assert abs(field(info, "totalEmissions") - 150) < 1e-9
assert abs(info["abatementCost"][0, 0] - 5000 / 9) < 1e-7
assert abs(info["abatementCost"][0, 1] - 2500 / 9) < 1e-7
assert abs(field(info, "commandControlCost") - 937.5) < 1e-9
assert field(info, "savingsVsCommandControl") > 100
# Equal allocation: firm 1 sells, firm 2 buys, amounts mirror.
q, info = run(
    "[q, info] = emissionstrading([100 100], [0 1; 0 2], 150, "
    "[75 75]);", "q")
net = info["netPosition"][0]
assert abs(net[0] + 25 / 3) < 1e-9
assert abs(net[1] - 25 / 3) < 1e-9
assert abs(info["permitCost"][0].sum()) < 1e-7
# Cap above baseline: price zero, no abatement.
q, info = run(
    "[q, info] = emissionstrading([100 100], [0 1; 0 2], 250);",
    "q")
assert field(info, "permitPrice") == 0
assert q.sum() == 0
# Win-win abatement (a < 0) happens even at price zero and can
# push emissions below a non-binding cap at negative cost.
q, info = run(
    "[q, info] = emissionstrading([100], [-10 1], 100);", "q")
assert abs(q[0, 0] - 10) < 1e-12
assert field(info, "permitPrice") == 0
assert abs(field(info, "totalEmissions") - 90) < 1e-12
assert abs(field(info, "totalAbatementCost") + 50) < 1e-12
# Zero cap: everyone abates everything, price at the highest MAC.
q, info = run(
    "[q, info] = emissionstrading([100 100], [0 1; 0 2], 0);",
    "q")
assert list(q[:, 0]) == [100, 100]
assert field(info, "totalEmissions") == 0
expect_error("[q, i] = emissionstrading([100], [0 0], 50);")
expect_error("[q, i] = emissionstrading([100], [0 1], -5);")
expect_error("[q, i] = emissionstrading([100 100], [0 1], 50);")
print("phase 810 emissionstrading: all tests passed")
