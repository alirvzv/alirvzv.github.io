#!/usr/bin/env python3
"""Phase 805 tests: batteryarbitrage.

Hand cases: two-period price spread at unit efficiency (profit
400) and at 0.9/0.9 efficiency (charge 10 MWh for 100, sell
8.1 MWh for 405, profit 305), degradation killing a thin spread,
and SOC continuity on a longer series.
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


sched, info = run(
    "[sched, info] = batteryarbitrage([10 50], [10 10 1 1 0]);",
    "sched")
assert abs(sched[0, 0] - 10) < 1e-9      # charge 10 MW
assert abs(sched[0, 2] - 10) < 1e-9      # SOC full
assert abs(sched[1, 1] - 10) < 1e-9      # discharge 10 MW
assert abs(sched[1, 2]) < 1e-9           # back to initial SOC
assert abs(field(info, "profit") - 400) < 1e-7
assert abs(field(info, "equivalentCycles") - 1) < 1e-9
# Efficiency 0.9 both ways.
sched, info = run(
    "[sched, info] = batteryarbitrage([10 50], "
    "[10 10 0.9 0.9 0]);", "sched")
assert abs(sched[0, 0] - 10) < 1e-9
assert abs(sched[0, 2] - 9) < 1e-9
assert abs(sched[1, 1] - 8.1) < 1e-9
assert abs(field(info, "profit") - 305) < 1e-7
# Degradation 30/MWh throughput wipes out a 10 -> 12 spread:
# best is to sit idle.
sched, info = run(
    "[sched, info] = batteryarbitrage([10 12], [10 10 1 1 0], "
    "30);", "sched")
assert abs(field(info, "profit")) < 1e-9
assert abs(sched[:, 0].sum() + sched[:, 1].sum()) < 1e-9
# Power limit binds: only 4 MW can move into the price spike.
sched, info = run(
    "[sched, info] = batteryarbitrage([10 10 100], "
    "[10 4 1 1 0]);", "sched")
assert abs(sched[2, 1] - 4) < 1e-9
assert abs(field(info, "profit") - 4 * 90) < 1e-7
# Start full, sell into the first spike, end empty on request.
sched, info = run(
    "[sched, info] = batteryarbitrage([80 10], [10 10 1 1 1], "
    "0, 1, 0);", "sched")
assert abs(sched[0, 1] - 10) < 1e-9
assert abs(field(info, "profit") - 800) < 1e-7
assert abs(field(info, "finalSoc")) < 1e-9
# Longer series: SOC stays in bounds and dynamics hold exactly.
prices = "[20 18 15 30 55 70 40 25 22 60 85 30]"
sched, info = run(
    f"[sched, info] = batteryarbitrage({prices}, "
    "[20 8 0.92 0.92 0.5]);", "sched")
soc = 10.0
for k in range(12):
    assert -1e-9 <= sched[k, 2] <= 20 + 1e-9
    soc = soc + 0.92 * sched[k, 0] - sched[k, 1] / 0.92
    assert abs(soc - sched[k, 2]) < 1e-7
assert abs(sched[-1, 2] - 10) < 1e-9     # final = initial
assert field(info, "profit") > 0
expect_error("[s, i] = batteryarbitrage([10 50], [10 10 1.2 1 0]);")
expect_error("[s, i] = batteryarbitrage([10 50], [10 10 1 1 1.5]);")
expect_error("[s, i] = batteryarbitrage([10], [10 1 1 1 0], 0, 1, 1);")
print("phase 805 batteryarbitrage: all tests passed")
