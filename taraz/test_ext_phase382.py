#!/usr/bin/env python3
"""Phase 382 tests: orbit. Exact circular/elliptic geometry."""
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

# Circular orbit mu=1, r=1: period 2pi, quarter points exact.
src = "[t, Y, info] = orbit(1, [1; 0], [0; 1], [0 pi/2 pi 2*pi]); "
y = val(src, "Y")
assert abs(y[1, 0]) < 1e-10 and abs(y[1, 1] - 1) < 1e-10
assert abs(y[2, 0] + 1) < 1e-10 and abs(y[2, 1]) < 1e-10
assert abs(y[3, 0] - 1) < 1e-9 and abs(y[3, 1]) < 1e-9
assert abs(num(src + "x = info.a;") - 1) < 1e-12
assert num(src + "x = info.e;") < 1e-12
assert abs(num(src + "x = info.period;") - 2 * math.pi) < 1e-12
assert abs(num(src + "x = info.energy;") + 0.5) < 1e-12
# Elliptic a=1, e=0.5 from periapsis r=0.5, v=sqrt(3):
# half a period later at apoapsis (-1.5, 0).
src2 = "[t, Y, info] = orbit(1, [0.5; 0], [0; sqrt(3)], [0 pi]); "
y2 = val(src2, "Y")
assert abs(y2[1, 0] + 1.5) < 1e-9 and abs(y2[1, 1]) < 1e-9
assert abs(num(src2 + "x = info.e;") - 0.5) < 1e-12
assert abs(num(src2 + "x = info.periapsis;") - 0.5) < 1e-12
assert abs(num(src2 + "x = info.apoapsis;") - 1.5) < 1e-12
# Hyperbolic flyby v=1.5 at r=1: e=1.25, energy conserved.
src3 = "[t, Y, info] = orbit(1, [1; 0], [0; 1.5], [0 2]); "
y3 = val(src3, "Y")[-1]
r = math.hypot(y3[0], y3[1])
energy = 0.5 * (y3[2] ** 2 + y3[3] ** 2) - 1 / r
assert abs(energy - 0.125) < 1e-10
assert abs(num(src3 + "x = info.e;") - 1.25) < 1e-12
assert r > 1
# J2 numeric mode with J2=0 matches the analytic circle.
src4 = "[t, Y] = orbit(1, [1; 0; 0], [0; 1; 0], [0 pi/2]," \
       " 'J2', 0, 'Re', 1); "
y4 = val(src4, "Y")[-1]
assert abs(y4[0]) < 1e-8 and abs(y4[1] - 1) < 1e-8
# Small J2 keeps a near-circular equatorial orbit near r=1.
src5 = "[t, Y] = orbit(1, [1; 0; 0], [0; 1; 0], [0 2*pi]," \
       " 'J2', 1e-3, 'Re', 0.5); "
y5 = val(src5, "Y")[-1]
assert abs(math.sqrt(y5[0] ** 2 + y5[1] ** 2 + y5[2] ** 2) - 1) < 0.01
expect_error("[t,Y] = orbit(-1, [1; 0], [0; 1], [0 1]);")
expect_error("[t,Y] = orbit(1, [0; 0], [0; 1], [0 1]);")
print("phase 382 orbit: all tests passed")
