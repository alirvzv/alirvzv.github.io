#!/usr/bin/env python3
"""Phase 723 tests: graspplan. Hand-computed expected values."""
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


# Two antipodal contacts with friction: force closure.
src = "[q, info] = graspplan([1 0 -1 0; -1 0 1 0], 0.5); "
assert bool(val(src + "x = info.forceClosure;", "x")[0, 0]) is True
assert num(src + "x = q;") > 0
assert num(src + "x = info.rank;") == 3
assert abs(num(src + "x = info.frictionAngleDeg;")
           - math.degrees(math.atan(0.5))) < 1e-12
# Frictionless antipodal contacts cannot resist torque or lateral
# force: no force closure, epsilon exactly 0.
src2 = "[q, info] = graspplan([1 0 -1 0; -1 0 1 0], 0); "
assert bool(val(src2 + "x = info.forceClosure;", "x")[0, 0]) is False
assert num(src2 + "x = q;") == 0
# One contact can never close.
src3 = "[q, info] = graspplan([1 0 -1 0], 1); "
assert bool(val(src3 + "x = info.forceClosure;", "x")[0, 0]) is False
# Holding weight: external wrench (0,-10,0), mu=0.5.  Friction at
# each side carries mu*N upward; 2*mu*N = 10 gives N = 10 per
# contact, total normal force 20.
src4 = ("[q, info] = graspplan([1 0 -1 0; -1 0 1 0], 0.5, "
        "'ExternalWrench', [0 -10 0]); ")
assert abs(num(src4 + "x = info.totalNormalForce;") - 20) < 1e-6
assert abs(num(src4 + "x = info.normalForces(1);") - 10) < 1e-6
assert abs(num(src4 + "x = info.normalForces(2);") - 10) < 1e-6
# Three contacts at 120 degrees on the unit circle, normals inward,
# mu = 0.5: force closure by symmetry.
rows = []
for deg in (0, 120, 240):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    rows.append(f"{c!r} {s!r} {-c!r} {-s!r}")
src5 = "[q, info] = graspplan([" + "; ".join(rows) + "], 0.5); "
assert bool(val(src5 + "x = info.forceClosure;", "x")[0, 0]) is True
# More friction cannot hurt epsilon.
lo = num("[q, info] = graspplan([1 0 -1 0; -1 0 1 0], 0.2); x = q;")
hi = num("[q, info] = graspplan([1 0 -1 0; -1 0 1 0], 1.0); x = q;")
assert hi >= lo > 0
expect_error("graspplan([1 0 0 0], 0.5);")
expect_error("graspplan([1 0 -1 0], -0.5);")
expect_error("graspplan([1 0 -1], 0.5);")
print("phase 723 graspplan: all tests passed")
