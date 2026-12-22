#!/usr/bin/env python3
"""Phase 729 tests: humanoid. Hand-computed expected values."""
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


# Natural frequency sqrt(9.81/0.8) and capture point v/w.
omega = math.sqrt(9.81 / 0.8)
src = "[t, com, zmp, info] = humanoid(0, 0.35); "
assert abs(num(src + "x = info.naturalFrequency;") - omega) < 1e-12
assert abs(num(src + "x = info.capturePoint;")
           - 0.35 / omega) < 1e-12
# Capture point 0.1 sits at the foot edge (half length 0.1): no
# step needed, COM settles over the capture point, no fall.
assert num(src + "x = info.stepCount;") == 0
assert bool(val(src + "x = info.fell;", "x")[0, 0]) is False
assert abs(num(src + "x = info.finalCom(1);")
           - 0.35 / omega) < 0.01
# Hard push: v = 1 gives capture 0.286, beyond the foot, so the
# robot steps onto the capture point and recovers.
src2 = "[t, com, zmp, info] = humanoid(0, 1); "
assert num(src2 + "x = info.stepCount;") >= 1
assert abs(num(src2 + "x = info.footsteps(2);") - 1 / omega) < 0.01
assert bool(val(src2 + "x = info.fell;", "x")[0, 0]) is False
assert abs(num(src2 + "x = info.finalCom(2);")) < 0.01
# Same push without stepping: ZMP saturates at the foot edge and
# the COM diverges -- the robot falls.
src3 = "[t, com, zmp, info] = humanoid(0, 1, 'Stepping', 0); "
assert bool(val(src3 + "x = info.fell;", "x")[0, 0]) is True
assert num(src3 + "x = max(zmp);") <= 0.1 + 1e-12
# Standing still is an exact equilibrium.
src4 = "[t, com, zmp, info] = humanoid(0, 0); "
assert abs(num(src4 + "x = info.finalCom(1);")) < 1e-12
assert num(src4 + "x = info.stepCount;") == 0
# A push impulse mid-stance triggers a step.
src5 = ("[t, com, zmp, info] = humanoid(0, 0, 'PushTime', 1, "
        "'PushVelocity', 0.8); ")
assert num(src5 + "x = info.stepCount;") >= 1
assert bool(val(src5 + "x = info.fell;", "x")[0, 0]) is False
expect_error("humanoid(0, 0, 'Height', 0);")
expect_error("humanoid(0, 0, 'FootHalfLength', -0.1);")
print("phase 729 humanoid: all tests passed")
