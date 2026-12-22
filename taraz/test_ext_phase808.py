#!/usr/bin/env python3
"""Phase 808 tests: hydroreservoir.

Hand case: 10 m3/s for one hour at head 100 m, eta 0.9 is
0.9 * 9810 * 100 * 36000 / 3.6e9 = 8.829 MWh; with prices
[10, 100] all water is held for the second hour.  Spill and
minimum-release behaviour are checked exactly.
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
    "[sched, info] = hydroreservoir([10 0], "
    "[10 0 100 0 100 0.9 1], [10 100]);", "sched")
assert abs(sched[0, 1]) < 1e-9            # hold everything
assert abs(sched[0, 0] - 0.036) < 1e-12   # 36000 m3 stored
assert abs(sched[1, 1] - 10) < 1e-9
assert abs(sched[1, 3] - 8.829) < 1e-9
assert abs(field(info, "totalEnergyMWh") - 8.829) < 1e-9
assert abs(field(info, "revenue") - 882.9) < 1e-7
assert abs(field(info, "finalStorage")) < 1e-12
# No prices: maximise energy, same total either hour.
sched, info = run(
    "[sched, info] = hydroreservoir([10 0], "
    "[10 0 100 0 100 0.9 1]);", "sched")
assert abs(field(info, "totalEnergyMWh") - 8.829) < 1e-9
# Full small reservoir, big inflow: turbine at max, spill rest.
# Inflow volume 0.36 Mm3, turbine 0.036, storage pinned at cap.
sched, info = run(
    "[sched, info] = hydroreservoir([100], "
    "[0.01 0.01 10 0 100 0.9 1]);", "sched")
assert abs(sched[0, 1] - 10) < 1e-9
assert abs(sched[0, 2] - 90) < 1e-9
assert abs(field(info, "totalSpillMm3") - 0.324) < 1e-12
assert abs(field(info, "finalStorage") - 0.01) < 1e-12
# Minimum release forces generation even at a zero price.
sched, info = run(
    "[sched, info] = hydroreservoir([0 20], "
    "[10 0.072 100 5 100 0.9 1], [0 100]);", "sched")
assert abs(sched[0, 1] - 5) < 1e-9
# Installed capacity: eta*rho*g*H*Qmax = 0.9*9810*100*100 W.
sched, info = run(
    "[sched, info] = hydroreservoir([10], "
    "[10 0 100 0 100 0.9 1]);", "sched")
assert abs(field(info, "installedMW") - 88.29) < 1e-9
expect_error(
    "[s, i] = hydroreservoir([0], [10 0 100 5 100 0.9 1]);")
expect_error(
    "[s, i] = hydroreservoir([10], [10 20 100 0 100 0.9 1]);")
expect_error(
    "[s, i] = hydroreservoir([10 5], [10 0 100 0 100 0.9 1], "
    "[10]);")
print("phase 808 hydroreservoir: all tests passed")
