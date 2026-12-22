#!/usr/bin/env python3
"""Phase 716 tests: kinematics. Hand-computed expected values."""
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
# Two unit links, q = [0, pi/2]: elbow (1,0), tip (1,1).
src = DH + "[T, info] = kinematics(dh, [0 pi/2]); "
assert abs(num(src + "x = info.position(1);") - 1) < 1e-12
assert abs(num(src + "x = info.position(2);") - 1) < 1e-12
assert abs(num(src + "x = info.position(3);")) < 1e-12
assert abs(num(src + "x = T(1,4);") - 1) < 1e-12
assert abs(num(src + "x = info.jointPositions(2,1);") - 1) < 1e-12
assert abs(num(src + "x = info.reach;") - math.sqrt(2)) < 1e-12
# Manipulability by hand: Jv = [[-1,-1],[1,0],[0,0]],
# Jv'*Jv = [[2,1],[1,1]], det 1, so manipulability 1.
assert abs(num(src + "x = info.manipulability;") - 1) < 1e-12
# Jacobian columns by hand at q = [0, pi/2].
assert abs(num(src + "x = info.jacobian(1,1);") + 1) < 1e-12
assert abs(num(src + "x = info.jacobian(2,1);") - 1) < 1e-12
assert abs(num(src + "x = info.jacobian(6,2);") - 1) < 1e-12
# Straight arm q = [pi/2, 0]: tip (0,2), singular, manipulability 0.
src2 = DH + "[T, info] = kinematics(dh, [pi/2 0]); "
assert abs(num(src2 + "x = info.position(2);") - 2) < 1e-12
assert abs(num(src2 + "x = info.manipulability;")) < 1e-12
# 3D arm: base rotation about z, then a link along x raised by
# alpha = pi/2 twist and d = 0.5: dh rows [0 pi/2 0 0; 1 0 0 0],
# q = [0 0] puts the tip at (1, 0, 0)... second joint axis is -y,
# q2 = pi/2 lifts the tip to (0, 0, 1) by the right-hand rule
# about -y?  Rotating x toward z needs -90 deg about +y, i.e.
# +90 deg about -y, so tip (0,0,1).
src3 = "[T, info] = kinematics([0 pi/2 0 0; 1 0 0 0], [0 pi/2]); "
assert abs(num(src3 + "x = info.position(1);")) < 1e-12
assert abs(num(src3 + "x = info.position(3);") - 1) < 1e-12
# Prismatic joint: q adds to d.
src4 = ("[T, info] = kinematics([0 0 0.2 0], 0.3, "
        "'JointType', 'p'); ")
assert abs(num(src4 + "x = info.position(3);") - 0.5) < 1e-12
assert abs(num(src4 + "x = info.jacobian(3,1);") - 1) < 1e-12
# Base transform shifts the tip.
src5 = (DH + "B = eye(4); B(1,4) = 10; "
        "[T, info] = kinematics(dh, [0 0], 'Base', B); ")
assert abs(num(src5 + "x = info.position(1);") - 12) < 1e-12
expect_error("kinematics([1 0 0], [0]);")
expect_error(DH + "kinematics(dh, [0]);")
expect_error(DH + "kinematics(dh, [0 0], 'JointType', 'rx');")
print("phase 716 kinematics: all tests passed")
