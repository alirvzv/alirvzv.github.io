#!/usr/bin/env python3
"""Phase 807 tests: windturbine.

Cubic-region power is hand-computed; the Weibull AEP is checked
against an independent finer-grid integration of the same curve
definition written out here.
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


params = "[2000 3 12 25 90]"
p, info = run(
    f"[P, info] = windturbine([0 3 7.5 12 20 24.9 25 26], "
    f"{params});", "P")
assert p[0, 0] == 0
assert abs(p[1, 0]) < 1e-12
cubic = 2000 * (7.5 ** 3 - 27) / (1728 - 27)
assert abs(p[2, 0] - cubic) < 1e-9
assert p[3, 0] == 2000
assert p[4, 0] == 2000
assert p[5, 0] == 2000
assert p[6, 0] == 0          # at cut-out: shut down
assert p[7, 0] == 0
area = math.pi * 45 ** 2
cp = 2000e3 / (0.5 * 1.225 * area * 1728)
assert abs(field(info, "cpRated") - cp) < 1e-12
assert abs(field(info, "sweptArea") - area) < 1e-9
# Weibull AEP vs independent integration (step 0.001).
p, info = run(f"[P, info] = windturbine([8], {params}, [2 8]);",
              "P")


def curve(v):
    if v < 3 or v >= 25:
        return 0.0
    if v >= 12:
        return 2000.0
    return 2000 * (v ** 3 - 27) / (1728 - 27)


total, dv = 0.0, 0.001
v = dv / 2
while v < 40:
    pdf = (2 / 8) * (v / 8) * math.exp(-(v / 8) ** 2)
    total += curve(v) * pdf * dv
    v += dv
aep = total * 8760 / 1000
assert abs(field(info, "aepMWh") - aep) / aep < 1e-3
assert abs(field(info, "capacityFactor") - total / 2000) < 1e-3
assert 0.2 < field(info, "capacityFactor") < 0.5
# Thin air lowers cubic-region power.
p_thin, _ = run(
    f"[P, info] = windturbine([7.5], {params}, 0, 0.9);", "P")
assert 0 < p_thin[0, 0] < cubic
# Betz-impossible turbine is rejected.
expect_error("[P, i] = windturbine([8], [20000 3 12 25 90]);")
expect_error(f"[P, i] = windturbine([8], [2000 12 3 25 90]);")
expect_error(f"[P, i] = windturbine([-1], {params});")
print("phase 807 windturbine: all tests passed")
