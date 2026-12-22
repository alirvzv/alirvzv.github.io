#!/usr/bin/env python3
"""Phase 372 tests: rosenbrock23. Exact solutions."""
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

# Stiff decay with analytic Jacobian: y(0.01)=exp(-10).
src = "[t, y, info] = rosenbrock23(@(t,y) -1000*y, [0 0.01 1], 1," \
      " 'Jacobian', @(t,y) -1000, 'RelTol', 1e-9, 'AbsTol', 1e-12); "
y = val(src, "y")
assert abs(y[1, 0] - math.exp(-10)) < 1e-8
assert abs(y[2, 0]) < 1e-10
# After the transient a stiff solver steps over the slow scale:
# y'=-1000(y-cos t)-sin t to t=10 needs far fewer than the ~3500
# steps explicit stability (h<2.78/1000) would force.
srcs = "[t, y, info] = rosenbrock23(@(t,y) -1000*(y-cos(t))-sin(t)," \
       " [0 10], 1, 'Jacobian', @(t,y) -1000, 'RelTol', 1e-6," \
       " 'AbsTol', 1e-9); "
assert abs(val(srcs, "y")[-1, 0] - math.cos(10)) < 1e-5
assert num(srcs + "x = info.nsteps;") < 2500
# Finite-difference Jacobian path, logistic y'=y(1-y), y(0)=1/2:
# exact y(t)=1/(1+exp(-t)).
src2 = "[t, y] = rosenbrock23(@(t,y) y*(1-y), [0 2], 0.5," \
       " 'RelTol', 1e-10, 'AbsTol', 1e-12); "
assert abs(val(src2, "y")[-1, 0] - 1 / (1 + math.exp(-2))) < 1e-8
# Non-autonomous stiff: y'=-1000(y-cos t)-sin t, y(0)=1 => cos t.
src3 = "[t, y] = rosenbrock23(@(t,y) -1000*(y-cos(t))-sin(t)," \
       " [0 1], 1, 'Jacobian', @(t,y) -1000, 'RelTol', 1e-9," \
       " 'AbsTol', 1e-11); "
assert abs(val(src3, "y")[-1, 0] - math.cos(1)) < 1e-7
# Oscillator system, exact sin/cos at t=1.
src4 = "[t, y] = rosenbrock23(@(t,y) [y(2); -y(1)], [0 1], [0;1]," \
       " 'RelTol', 1e-10, 'AbsTol', 1e-12); "
y4 = val(src4, "y")[-1]
assert abs(y4[0] - math.sin(1)) < 1e-8
assert abs(y4[1] - math.cos(1)) < 1e-8
# Backward integration recovers the initial value.
src5 = "[t, y] = rosenbrock23(@(t,y) -y, [1 0], exp(-1)," \
       " 'RelTol', 1e-10); "
assert abs(val(src5, "y")[-1, 0] - 1) < 1e-8
expect_error("[t,y] = rosenbrock23(@(t,y) -y, [0 1], 1,"
             " 'Jacobian', @(t,y) [1 2; 3 4]);")
expect_error("[t,y] = rosenbrock23(@(t,y) -y, [0 0], 1);")
print("phase 372 rosenbrock23: all tests passed")
