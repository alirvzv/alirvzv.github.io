#!/usr/bin/env python3
"""Phase 809 tests: carbonfootprint + lca (hand arithmetic)."""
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


per, info = run(
    "[per, info] = carbonfootprint([100 50], [0.5 2]);", "per")
assert list(per[:, 0]) == [50, 100]
assert field(info, "totalKg") == 150
assert abs(field(info, "totalTonnes") - 0.15) < 1e-15
assert abs(info["shares"][0, 0] - 1 / 3) < 1e-15
assert abs(info["shares"][0, 1] - 2 / 3) < 1e-15
# Gas matrix with GWP: 10 units * (2 kg CO2 + 0.1 kg CH4 * 28).
per, info = run(
    "[per, info] = carbonfootprint([10], [2 0.1], [1 28]);",
    "per")
assert abs(per[0, 0] - 48) < 1e-12
assert list(info["perGasKg"][0]) == [20, 1]
# Sequestration (negative activity) nets against emissions.
per, info = run(
    "[per, info] = carbonfootprint([100 -30], [1 1]);", "per")
assert field(info, "totalKg") == 70
# LCA: demand 10 of process 2 needs 5 of process 1; emissions
# 2*5 + 3*10 = 40, contributions [10, 30].
impact, info = run(
    "[impact, info] = lca([1 -0.5; 0 1], [0 10], [2 3], [1]);",
    "impact")
assert abs(impact[0, 0] - 40) < 1e-12
assert list(info["scaling"][0]) == [5, 10]
assert list(info["inventory"][0]) == [40]
assert list(info["contributions"][0]) == [10, 30]
# Two emissions with characterisation: CO2 40 kg * 1 + CH4
# (0.1*5 + 0.2*10 = 2.5 kg) * 28 = 110.
impact, info = run(
    "[impact, info] = lca([1 -0.5; 0 1], [0 10], "
    "[2 3; 0.1 0.2], [1 28]);", "impact")
assert abs(impact[0, 0] - 110) < 1e-12
assert abs(info["contributions"][0].sum() - 110) < 1e-12
expect_error("[p, i] = carbonfootprint([1 2], [0.5]);")
expect_error("[p, i] = carbonfootprint([10], [2 0.1]);")
expect_error("[x, i] = lca([1 1; 1 1], [1 1], [1 1], [1]);")
expect_error("[x, i] = lca([1 0; 0 1], [1 1 1], [1 1], [1]);")
print("phase 809 carbonfootprint+lca: all tests passed")
