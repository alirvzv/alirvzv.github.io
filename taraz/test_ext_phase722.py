#!/usr/bin/env python3
"""Phase 722 tests: slamrobot. Hand-computed expected values."""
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


# Stationary robot, landmark at (3,4): range 5, bearing atan2(4,3).
# Exact repeated sightings keep the landmark at (3,4) and the pose
# at the origin; its covariance shrinks below the first-sighting
# value (range var 0.01, bearing var 0.001 at range 5 gives trace
# about 0.01 + 25*0.001 = 0.035 at birth).
brg = repr(math.atan2(4, 3))
obs = "; ".join(f"{k} 1 5 {brg}" for k in range(1, 11))
src = (f"[pose, lm, info] = slamrobot(zeros(10,2), [{obs}], "
       "'ProcessNoise', 0); ")
assert abs(num(src + "x = lm(1,1);") - 3) < 1e-6
assert abs(num(src + "x = lm(1,2);") - 4) < 1e-6
assert abs(num(src + "x = pose(end,1);")) < 1e-6
assert num(src + "x = info.landmarkCovarianceTrace(1);") < 0.035
assert num(src + "x = info.landmarkCount;") == 1
# Moving robot: v=1 for 3 steps along x, landmark fixed at (3,4).
# Ranges/bearings by hand from poses (1,0), (2,0), (3,0).
rows = []
for step, px in ((1, 1), (2, 2), (3, 3)):
    dx, dy = 3 - px, 4
    rows.append(f"{step} 1 {math.hypot(dx, dy)!r} "
                f"{math.atan2(dy, dx)!r}")
src2 = ("[pose, lm, info] = slamrobot([1 0; 1 0; 1 0], ["
        + "; ".join(rows) + "], 'ProcessNoise', 0); ")
assert abs(num(src2 + "x = pose(end,1);") - 3) < 1e-6
assert abs(num(src2 + "x = lm(1,1);") - 3) < 1e-6
assert abs(num(src2 + "x = lm(1,2);") - 4) < 1e-6
# Two landmarks, second never observed after id 2 exists only via a
# later row: id 2 seen once at (0,2) from the origin.
src3 = (f"[pose, lm, info] = slamrobot(zeros(2,2), "
        f"[1 1 5 {brg}; 2 2 2 {math.pi/2!r}], 'ProcessNoise', 0); ")
assert num(src3 + "x = info.landmarkCount;") == 2
assert abs(num(src3 + "x = lm(2,2);") - 2) < 1e-6
expect_error("slamrobot([0 0], [2 1 5 0]);")
expect_error("slamrobot([0 0], [1 1 -5 0]);")
expect_error("slamrobot([0 0 0], [1 1 5 0]);")
print("phase 722 slamrobot: all tests passed")
