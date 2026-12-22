#!/usr/bin/env python3
"""Phase 467 tests: pipeflow Colebrook + Hagen-Poiseuille."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Laminar: Hagen-Poiseuille dp = 128 mu L Q / (pi D^4), f = 64/Re.
src = "[dp, info] = pipeflow(5e-5, 0.05, 10, 1000, 0.001, 0); "
dp_hp = 128 * 0.001 * 10 * 5e-5 / (math.pi * 0.05 ** 4)
assert abs(num(src + "x = dp;") - dp_hp) / dp_hp < 1e-12
re = num(src + "x = info.Re;")
assert re < 2300
assert abs(num(src + "x = info.frictionFactor;") - 64.0 / re) < 1e-12
assert val(src + "x = info.regime;", "x") == "laminar"
vel = 5e-5 / (math.pi * 0.05 ** 2 / 4)
assert abs(num(src + "x = info.velocity;") - vel) < 1e-12
assert abs(re - 1000 * vel * 0.05 / 0.001) < 1e-9

# Turbulent commercial steel, water: Q=0.01, D=0.1, L=100.
src2 = "[dp, info] = pipeflow(0.01, 0.1, 100, 1000, 0.001, 0.000045); "
f = num(src2 + "x = info.frictionFactor;")
re2 = num(src2 + "x = info.Re;")
rel = 0.000045 / 0.1
# Independent check: f must satisfy the Colebrook equation itself.
lhs = 1.0 / math.sqrt(f)
rhs = -2.0 * math.log10(rel / 3.7 + 2.51 / (re2 * math.sqrt(f)))
assert abs(lhs - rhs) < 1e-10, (lhs, rhs)
# Haaland explicit approximation agrees to well under 2%.
f_haal = (-1.8 * math.log10((rel / 3.7) ** 1.11 + 6.9 / re2)) ** -2
assert abs(f - f_haal) / f < 0.02
# Moody-chart sanity: Re ~ 1.27e5, eps/D = 4.5e-4 -> f ~ 0.0185.
assert 0.017 < f < 0.020, f
assert val(src2 + "x = info.regime;", "x") == "turbulent"
v2 = 0.01 / (math.pi * 0.01 / 4)
dp_expect = f * (100 / 0.1) * 0.5 * 1000 * v2 ** 2
assert abs(num(src2 + "x = dp;") - dp_expect) / dp_expect < 1e-12

# Fully rough limit: f -> 1/[-2 log10(eps/(3.7 D))]^2 as Re -> inf.
src3 = "[dp, info] = pipeflow(0.7854, 0.1, 10, 1000, 0.001, 0.001); "
f_rough = 1.0 / (-2.0 * math.log10(0.01 / 3.7)) ** 2
assert abs(num(src3 + "x = info.frictionFactor;")
           - f_rough) / f_rough < 0.01

# Smooth pipe at Re = 1e5: Blasius f = 0.3164 Re^-1/4 = 0.01779,
# Colebrook smooth value is close (within 3%).
q_smooth = (1e5 * 0.001 / (1000 * 0.1)) * (math.pi * 0.01 / 4)
src4 = f"[dp, info] = pipeflow({q_smooth!r}, 0.1, 10, 1000, 0.001, 0); "
assert abs(num(src4 + "x = info.Re;") - 1e5) / 1e5 < 1e-9
assert abs(num(src4 + "x = info.frictionFactor;")
           - 0.3164 * 1e5 ** -0.25) / (0.3164 * 1e5 ** -0.25) < 0.03

# Minor losses and elevation add exactly: dp increases by
# K rho V^2/2 + rho g dz.
src5 = ("[dp, info] = pipeflow(0.01, 0.1, 100, 1000, 0.001, "
        "0.000045, 'MinorK', 5, 'Elevation', 3); ")
extra = 5 * 0.5 * 1000 * v2 ** 2 + 1000 * 9.81 * 3
assert abs(num(src5 + "x = dp;")
           - (num(src2 + "x = dp;") + extra)) < 1e-6
assert abs(num(src5 + "x = info.dpElevation;") - 29430.0) < 1e-9
assert abs(num(src5 + "x = info.headLoss;")
           - num(src5 + "x = dp;") / (1000 * 9.81)) < 1e-12

expect_error("[dp, i] = pipeflow(0, 0.1, 100, 1000, 0.001, 0);")
expect_error("[dp, i] = pipeflow(0.01, -0.1, 100, 1000, 0.001, 0);")
expect_error("[dp, i] = pipeflow(0.01, 0.1, 100, 1000, 0, 0);")
expect_error("[dp, i] = pipeflow(0.01, 0.1, 100, 1000, 0.001, 0.06);")
expect_error("[dp, i] = pipeflow(0.01, 0.1, 100, 1000, 0.001);")
print("phase 467 pipeflow: all tests passed")
