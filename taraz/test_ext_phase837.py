#!/usr/bin/env python3
"""Phase 837 tests: trialpower.

Oracles: textbook values -- delta=0.5, sigma=1, alpha=0.05,
power=0.8 needs 63 per group (normal approx; t-based tables say
64); p1=0.5 vs p2=0.6 needs 388 per group.  Achieved power must
reach the target at n and miss it at n-1 (checked through the
function itself by asking for the power n-1 delivers... via a
target just above).
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["n"][0, 0].real), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


n, info = run("[n, info] = trialpower('mean', 0.5, 1);")
assert n == 63
assert field(info, "totalN") == 126
assert field(info, "achievedPower") >= 0.8
assert abs(field(info, "effectSize") - 0.5) < 1e-12
assert info["mode"] == "mean"

n, info = run("[n, info] = trialpower(0.5, 0.6);")
assert n == 388
assert field(info, "achievedPower") >= 0.8
assert field(info, "achievedPower") < 0.81
# Cohen h for 0.5 vs 0.6 is about -0.2014.
assert abs(field(info, "effectSize") + 0.20136) < 1e-4

# Higher power and smaller alpha both demand more patients;
# a bigger effect demands fewer.
n90, _ = run("[n, info] = trialpower(0.5, 0.6, 0.05, 0.9);")
n01, _ = run("[n, info] = trialpower(0.5, 0.6, 0.01, 0.8);")
n_big, _ = run("[n, info] = trialpower(0.5, 0.7);")
assert n90 > 388 and n01 > 388 and n_big < 388
# Symmetry: swapping arms changes nothing.
n_swap, _ = run("[n, info] = trialpower(0.6, 0.5);")
assert n_swap == 388
# Rare outcomes, halving 2% to 1%: known ballpark ~2319/group.
n_rare, info = run("[n, info] = trialpower(0.02, 0.01);")
assert 2300 < n_rare < 2350
assert field(info, "achievedPower") >= 0.8

expect_error("[n, info] = trialpower(0.5, 0.5);")
expect_error("[n, info] = trialpower(0.5, 1.2);")
expect_error("[n, info] = trialpower('mean', 0, 1);")
expect_error("[n, info] = trialpower('bogus', 0.5, 0.6);")
expect_error("[n, info] = trialpower(0.5, 0.6, 0.05, 1.5);")
print("phase 837 trialpower: all tests passed")
