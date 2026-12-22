#!/usr/bin/env python3
"""Phase 801 tests: powerflow (Newton-Raphson AC power flow).

The two-bus lossless case is solved in closed form here: with
x = 0.1, slack 1<0 and PQ injection P = -0.5, Q = 0, the
equations 10 v sin(theta) = -0.5 and v = cos(theta) give
sin(2 theta) = -0.1.
"""
import math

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


# Two-bus closed form.
out, info = run(
    "[out, info] = powerflow([3 0 0 1 0; 1 -0.5 0 1 0], "
    "[1 2 0 0.1 0]);", "out")
theta = 0.5 * math.asin(-0.1)
v2 = math.cos(theta)
assert abs(out[1, 0] - v2) < 1e-9
assert abs(out[1, 1] - math.degrees(theta)) < 1e-7
assert abs(out[1, 2] + 0.5) < 1e-9
assert abs(out[1, 3]) < 1e-9
# Lossless line: slack supplies exactly the load, no losses.
assert abs(field(info, "slackP") - 0.5) < 1e-9
assert abs(field(info, "totalLossP")) < 1e-12
assert field(info, "maxMismatch") < 1e-10
assert field(info, "converged") == 1
flows = info["branchFlows"]
assert abs(flows[0, 2] - 0.5) < 1e-9      # Pf slack -> load
assert abs(flows[0, 4] + 0.5) < 1e-9      # Pt into bus 2 side
# Resistive line: losses positive, power balance exact.
out, info = run(
    "[out, info] = powerflow([3 0 0 1.02 0; 2 0.6 0 1.01 0; "
    "1 -1.0 -0.4 1 0], [1 2 0.02 0.06 0.03; 1 3 0.03 0.09 0.02; "
    "2 3 0.025 0.07 0.025]);", "out")
assert abs(out[1, 0] - 1.01) < 1e-12     # PV voltage held
assert abs(out[1, 2] - 0.6) < 1e-9       # PV active power held
assert abs(out[2, 2] + 1.0) < 1e-9
assert abs(out[2, 3] + 0.4) < 1e-9
loss = field(info, "totalLossP")
assert loss > 0
assert abs(out[:, 2].sum() - loss) < 1e-9
assert abs(field(info, "slackP") - out[0, 2]) < 1e-12
assert 0.9 < out[2, 0] < 1.02
# Line charging raises voltage at a lightly loaded bus.
out, info = run(
    "[out, info] = powerflow([3 0 0 1 0; 1 -0.05 0 1 0], "
    "[1 2 0.01 0.1 0.4]);", "out")
assert out[1, 0] > 1.0
expect_error("[o, i] = powerflow([1 -0.5 0 1 0; 1 -0.5 0 1 0], "
             "[1 2 0 0.1 0]);")                       # no slack
expect_error("[o, i] = powerflow([3 0 0 1 0; 3 0 0 1 0], "
             "[1 2 0 0.1 0]);")                       # two slacks
expect_error("[o, i] = powerflow([3 0 0 1 0; 1 -0.5 0 1 0; "
             "1 -0.2 0 1 0], [1 2 0 0.1 0]);")        # disconnected
expect_error("[o, i] = powerflow([3 0 0 1 0; 1 -50 0 1 0], "
             "[1 2 0 0.1 0]);")                       # impossible load
expect_error("[o, i] = powerflow([3 0 0 1 0; 1 -0.5 0 1 0], "
             "[1 2 0 0 0]);")                         # zero impedance
expect_error("[o, i] = powerflow([9 0 0 1 0; 1 -0.5 0 1 0], "
             "[1 2 0 0.1 0]);")                       # bad type
print("phase 801 powerflow: all tests passed")
