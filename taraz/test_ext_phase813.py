#!/usr/bin/env python3
"""Phase 813 tests: degreedays (hand arithmetic)."""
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


daily, info = run(
    "[daily, info] = degreedays([10 18 24 30], [18 24], "
    "[2 0.9 3]);", "daily")
assert list(daily[:, 0]) == [8, 0, 0, 0]
assert list(daily[:, 1]) == [0, 0, 0, 6]
assert field(info, "totalHDD") == 8
assert field(info, "totalCDD") == 6
assert field(info, "days") == 4
assert abs(field(info, "meanTemp") - 20.5) < 1e-15
# Energy: UA*24*DD/efficiency.
assert abs(field(info, "heatingEnergyKWh") - 2 * 24 * 8 / 0.9) \
    < 1e-12
assert abs(field(info, "coolingEnergyKWh") - 2 * 24 * 6 / 3) \
    < 1e-12
# Growing degree days, base 10 cap 30: 0 + 8 + 14 + 20 = 42.
assert field(info, "growingDegreeDays") == 42
# Min/max matrix: means 15 and 25 -> HDD 3, CDD 1 (defaults).
daily, info = run(
    "[daily, info] = degreedays([10 20; 20 30]);", "daily")
assert list(daily[:, 0]) == [3, 0]
assert list(daily[:, 1]) == [0, 1]
assert field(info, "heatingEnergyKWh") == 0
# A cold snap month: 30 days at 0 C -> 540 HDD at base 18.
daily, info = run(
    "[daily, info] = degreedays(zeros(1, 30));", "daily")
assert field(info, "totalHDD") == 540
expect_error("[d, i] = degreedays([10 20], [24 18]);")
expect_error("[d, i] = degreedays([20 10; 5 15]);")
expect_error("[d, i] = degreedays([10 20], [18 24], [0 0.9 3]);")
print("phase 813 degreedays: all tests passed")
