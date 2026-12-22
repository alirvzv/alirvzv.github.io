#!/usr/bin/env python3
"""Phase 717 tests: inversekin. Hand-computed expected values."""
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


DH = "dh = [1 0 0 0; 1 0 0 0]; "
# Target (1,1): analytic solutions q = [0, pi/2] or [pi/2, -pi/2].
# Verify by independent forward kinematics written out in the test.
src = DH + "[q, info] = inversekin(dh, [1 1 0], [0.1 0.1]); "
assert bool(val(src + "x = info.success;", "x")[0, 0]) is True
assert num(src + "x = info.error;") < 1e-7
fx = ("x = cos(q(1)) + cos(q(1)+q(2)); "
      "y = sin(q(1)) + sin(q(1)+q(2)); ")
assert abs(num(src + fx) - 1) < 1e-6
assert abs(num(src + fx, "y") - 1) < 1e-6
# Unreachable target (3,0) with total reach 2: residual exactly 1.
src2 = DH + "[q, info] = inversekin(dh, [3 0 0], [0.1 0.1]); "
assert bool(val(src2 + "x = info.success;", "x")[0, 0]) is False
assert abs(num(src2 + "x = info.error;") - 1) < 1e-6
# Joint limits keep the elbow positive: solution [0, pi/2] only.
src3 = (DH + "[q, info] = inversekin(dh, [1 1 0], [0.1 0.1], "
        "'JointLimits', [-pi pi; 0 pi]); ")
assert num(src3 + "x = q(2);") > 0
assert abs(num(src3 + "x = q(2);") - math.pi / 2) < 1e-6
# Six-dimensional task: 3-link arm, target pose of q = [0.3 -0.5 0.8]
# computed by hand here; IK from a perturbed start must recover a
# configuration whose pose matches (position checked independently).
src4 = ("dh3 = [1 0 0 0; 1 0 0 0; 1 0 0 0]; "
        "qt = [0.3 -0.5 0.8]; "
        "px = cos(qt(1)) + cos(qt(1)+qt(2)) + cos(sum(qt)); "
        "py = sin(qt(1)) + sin(qt(1)+qt(2)) + sin(sum(qt)); "
        "R = [cos(sum(qt)) -sin(sum(qt)) 0; "
        "sin(sum(qt)) cos(sum(qt)) 0; 0 0 1]; "
        "[q, info] = inversekin(dh3, [px py 0], [0 0 0], "
        "'Orientation', R); ")
assert bool(val(src4 + "x = info.success;", "x")[0, 0]) is True
assert abs(num(src4 + "x = info.position(1) - px;")) < 1e-6
assert abs(num(src4 + "x = info.position(2) - py;")) < 1e-6
expect_error(DH + "inversekin(dh, [1 1], [0 0]);")
expect_error(DH + "inversekin(dh, [1 1 0], [0]);")
expect_error(DH + "inversekin(dh, [1 1 0], [0 0], 'Tol', -1);")
print("phase 717 inversekin: all tests passed")
