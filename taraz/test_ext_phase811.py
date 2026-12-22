#!/usr/bin/env python3
"""Phase 811 tests: hardycross.

Parallel pipes split flow by the Hazen-Williams diameter ratio
Q1/Q2 = (d1/d2)^(4.87/1.852); a triangle network is checked for
exact nodal continuity and zero loop head residual; a single
pipe matches the Hazen-Williams formula directly.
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


q, info = run(
    "[Q, info] = hardycross([1 2 1000 0.3 130; 1 2 1000 0.2 130], "
    "[-0.1 0.1]);", "Q")
ratio = (0.3 / 0.2) ** (4.87 / 1.852)
q2 = 0.1 / (1 + ratio)
assert abs(q[1, 0] - q2) < 1e-10
assert abs(q[0, 0] - (0.1 - q2)) < 1e-10
# Equal head loss in both parallel pipes.
assert abs(info["headLoss"][0, 0]
           - info["headLoss"][0, 1]) < 1e-9
assert field(info, "loops") == 1
# Single pipe: Q is the demand, hf from the formula.
q, info = run(
    "[Q, info] = hardycross([1 2 500 0.25 120], [-0.08 0.08], "
    "[1 100]);", "Q")
assert abs(q[0, 0] - 0.08) < 1e-12
hf = 10.67 * 500 * 0.08 ** 1.852 / (120 ** 1.852 * 0.25 ** 4.87)
assert abs(info["headLoss"][0, 0] - hf) < 1e-12
assert abs(info["nodeHeads"][0, 0] - 100) < 1e-12
assert abs(info["nodeHeads"][0, 1] - (100 - hf)) < 1e-12
vel = 0.08 / (math.pi * 0.125 ** 2)
assert abs(info["velocities"][0, 0] - vel) < 1e-12
# Triangle: continuity at every node, loop residual ~ 0, heads
# fall away from the supply node.
q, info = run(
    "[Q, info] = hardycross([1 2 800 0.3 130; 2 3 600 0.25 130; "
    "1 3 1000 0.3 130], [-0.15 0.05 0.1], [1 50]);", "Q")
q12, q23, q13 = q[0, 0], q[1, 0], q[2, 0]
assert abs(q12 + q13 - 0.15) < 1e-12
assert abs(q12 - q23 - 0.05) < 1e-12
assert abs(q23 + q13 - 0.1) < 1e-12
assert field(info, "maxLoopResidual") < 1e-9
heads = info["nodeHeads"][0]
assert heads[0] == 50
assert heads[1] < 50 and heads[2] < 50
# Loop head balance: hf12 + hf23 - hf13 = 0.
hl = info["headLoss"][0]
assert abs(hl[0] + hl[1] - hl[2]) < 1e-9
expect_error(
    "[Q, i] = hardycross([1 2 100 0.3 130], [-0.1 0.05]);")
expect_error(
    "[Q, i] = hardycross([1 2 100 0.3 130], [-0.1 0.1 0]);")
expect_error(
    "[Q, i] = hardycross([1 2 100 0 130], [-0.1 0.1]);")
print("phase 811 hardycross: all tests passed")
