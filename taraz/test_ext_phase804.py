#!/usr/bin/env python3
"""Phase 804 tests: economicdispatch.

Hand case: a = [0.05, 0.1], b = [10, 20], demand 150 gives
lambda = 70/3, P = [400/3, 50/3].  The loss case is verified
against the KKT penalty-factor condition computed independently
here, plus exact power balance including losses.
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


p, info = run(
    "[P, info] = economicdispatch([0.05 10 0 0 200; "
    "0.1 20 0 0 200], 150);", "P")
assert abs(p[0, 0] - 400 / 3) < 1e-8
assert abs(p[1, 0] - 50 / 3) < 1e-8
assert abs(field(info, "lambda") - 70 / 3) < 1e-8
cost = 0.05 * (400 / 3) ** 2 + 10 * 400 / 3 \
    + 0.1 * (50 / 3) ** 2 + 20 * 50 / 3
assert abs(field(info, "totalCost") - cost) < 1e-7
assert abs(field(info, "losses")) < 1e-12
# Bound active: demand 100 puts the expensive unit at zero.
p, info = run(
    "[P, info] = economicdispatch([0.05 10 0 0 200; "
    "0.1 20 0 0 200], 100);", "P")
assert abs(p[0, 0] - 100) < 1e-8
assert abs(p[1, 0]) < 1e-8
# Pmin respected even when a unit is expensive.
p, info = run(
    "[P, info] = economicdispatch([0.05 10 0 0 200; "
    "0.1 20 0 30 200], 100);", "P")
assert abs(p[1, 0] - 30) < 1e-8
assert abs(p[0, 0] - 70) < 1e-8
# Linear costs: merit order fills the cheap unit first.
p, info = run(
    "[P, info] = economicdispatch([0 10 0 0 80; 0 25 0 0 80], "
    "100);", "P")
assert abs(p[0, 0] - 80) < 1e-8
assert abs(p[1, 0] - 20) < 1e-8
assert abs(field(info, "totalCost") - (800 + 500)) < 1e-7
# Losses: B = diag(1e-4, 2e-4); verify balance and the KKT
# condition (2aP+b)/(1 - 2 B_ii P_i) equal across free units.
p, info = run(
    "[P, info] = economicdispatch([0.05 10 0 0 300; "
    "0.1 20 0 0 300], 150, [0.0001 0; 0 0.0002]);", "P")
p1, p2 = p[0, 0], p[1, 0]
loss = 1e-4 * p1 ** 2 + 2e-4 * p2 ** 2
assert abs(field(info, "losses") - loss) < 1e-7
assert abs(p1 + p2 - 150 - loss) < 1e-7
kkt1 = (0.1 * p1 + 10) / (1 - 2e-4 * p1)
kkt2 = (0.2 * p2 + 20) / (1 - 4e-4 * p2)
assert abs(kkt1 - kkt2) < 1e-4
assert abs(field(info, "lambda") - kkt1) < 1e-4
expect_error("[P, info] = economicdispatch([0.05 10 0 0 50], 80);")
expect_error("[P, info] = economicdispatch([0.05 10 0 60 200], 30);")
expect_error("[P, info] = economicdispatch([0.05 10 0 0 200], "
             "100, [0.1 0; 0 0.1]);")
print("phase 804 economicdispatch: all tests passed")
