#!/usr/bin/env python3
"""Phase 373 tests: ode15i. Exact DAE solutions."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Implicit ODE yp + y = 0, y(0)=1 => exp(-t), yp=-exp(-t).
src = "[t, y, yp, info] = ode15i(@(t,y,yp) yp + y, [0 1], 1, -1," \
      " 'RelTol', 1e-10, 'AbsTol', 1e-12); "
assert abs(val(src, "y")[-1, 0] - math.exp(-1)) < 1e-8
assert abs(val(src, "yp")[-1, 0] + math.exp(-1)) < 1e-7
# Index-1 DAE: y1' = -y1 + y2, 0 = y2 - sin t; y1(0)=0.
# Exact y1 = (sin t - cos t + exp(-t))/2, y2 = sin t.
src2 = ("[t, y, yp] = ode15i(@(t,y,yp) [yp(1)+y(1)-y(2);"
        " y(2)-sin(t)], [0 1], [0;0], [0;1], 'RelTol', 1e-10,"
        " 'AbsTol', 1e-12); ")
y2 = val(src2, "y")[-1]
exact1 = (math.sin(1) - math.cos(1) + math.exp(-1)) / 2
assert abs(y2[0] - exact1) < 1e-8
assert abs(y2[1] - math.sin(1)) < 1e-9
# Nonlinear implicit: yp + y^3 = 0, y(0)=1 => 1/sqrt(1+2t).
src3 = "[t, y] = ode15i(@(t,y,yp) yp + y^3, [0 4], 1, -1," \
       " 'RelTol', 1e-10, 'AbsTol', 1e-12); "
assert abs(val(src3, "y")[-1, 0] - 1 / 3) < 1e-8
# Algebraic constraint held at every output point: y2 = sin t.
t2 = val(src2, "t").ravel()
yy = val(src2, "y")
assert max(abs(yy[i, 1] - math.sin(t2[i]))
           for i in range(len(t2))) < 1e-8
# Inconsistent initial derivative is an error, not drift.
expect_error("[t,y] = ode15i(@(t,y,yp) yp + y, [0 1], 1, 5);")
expect_error("[t,y] = ode15i(@(t,y,yp) yp + y, [0 1], [1;2], -1);")
print("phase 373 ode15i: all tests passed")
