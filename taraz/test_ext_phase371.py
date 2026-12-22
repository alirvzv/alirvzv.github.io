#!/usr/bin/env python3
"""Phase 371 tests: odebdf. Exact exponentials / known Robertson."""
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

# Stiff decay y'=-1000y, y(0)=1: y(0.01)=exp(-10), y(1)~0.
src = "[t, y, info] = odebdf(@(t,y) -1000*y, [0 0.01 1], 1, " \
      "'Jacobian', @(t,y) -1000, 'RelTol', 1e-10, 'AbsTol', 1e-13); "
y = val(src, "y")
assert abs(y[1, 0] - math.exp(-10)) < 1e-9
assert abs(y[2, 0]) < 1e-12
assert num(src + "x = info.njev;") >= 1
assert num(src + "x = info.nfev;") > 0
# Mass matrix: 2y' = -2y  =>  y = exp(-t).
srcm = "[t, y] = odebdf(@(t,y) -2*y, [0 1], 1, 'Mass', 2, " \
       "'RelTol', 1e-10); "
assert abs(val(srcm, "y")[-1, 0] - math.exp(-1)) < 1e-8
# Linear stiff system with eigenvalues -1, -1000 (rotation-free):
# y1'=-y1, y2'=-1000(y2-cos t)-sin t  => y2=cos t if y2(0)=1.
src2 = ("[t, y] = odebdf(@(t,y) [-y(1); -1000*(y(2)-cos(t))-sin(t)],"
        " [0 1], [1; 1], 'Jacobian', @(t,y) [-1 0; 0 -1000],"
        " 'RelTol', 1e-9, 'AbsTol', 1e-11); ")
y2 = val(src2, "y")
assert abs(y2[-1, 0] - math.exp(-1)) < 1e-7
assert abs(y2[-1, 1] - math.cos(1)) < 1e-7
# Event: y=exp(-t) crosses 0.5 at t=ln 2, terminal.
srce = ("[t, y, info] = odebdf(@(t,y) -y, [0 5], 1, 'Events',"
        " @(t,y) [y(1)-0.5, 1, -1], 'RelTol', 1e-10); ")
assert abs(num(srce + "x = info.te(1);") - math.log(2)) < 1e-8
assert abs(num(srce + "x = info.ye(1);") - 0.5) < 1e-8
assert abs(val(srce, "t")[-1, 0] - math.log(2)) < 1e-8
# Robertson chemistry at t=40 (Hairer reference values) and mass.
srcr = ("[t, y] = odebdf(@(t,y) [-0.04*y(1)+1e4*y(2)*y(3);"
        " 0.04*y(1)-1e4*y(2)*y(3)-3e7*y(2)^2; 3e7*y(2)^2],"
        " [0 40], [1;0;0], 'RelTol', 1e-10, 'AbsTol', 1e-13); ")
yr = val(srcr, "y")[-1]
assert abs(yr[0] - 0.715826365728394) < 1e-6
assert abs(yr[1] - 9.18553477366594e-06) < 1e-9
assert abs(yr[2] - 0.284164448911716) < 1e-6
assert abs(sum(yr) - 1) < 1e-9
expect_error("[t,y] = odebdf(@(t,y) -y, [0 1], 1, 'Mass', 0);")
expect_error("[t,y] = odebdf(@(t,y) -y, [0 1], 1, 'RelTol', -1);")
expect_error("[t,y] = odebdf(@(t,y) -y, [1 1], 1);")
print("phase 371 odebdf: all tests passed")
