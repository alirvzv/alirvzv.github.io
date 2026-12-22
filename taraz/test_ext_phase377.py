#!/usr/bin/env python3
"""Phase 377 tests: ode45ev. Exact event times / dense values."""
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

# Terminal event y=0.5 at t=ln 2.
src = "[t, y, te, ye, ie] = ode45ev(@(t,y) -y, [0 5], 1," \
      " @(t,y) [y(1)-0.5, 1, -1]); "
assert abs(num(src + "x = te(1);") - math.log(2)) < 1e-9
assert abs(num(src + "x = ye(1);") - 0.5) < 1e-9
assert num(src + "x = ie(1);") == 1
# Direction filter: increasing crossing never happens for exp decay.
src2 = "[t, y, te] = ode45ev(@(t,y) -y, [0 5], 1," \
       " @(t,y) [y(1)-0.5, 0, 1]); "
assert val(src2, "te").size == 0
# Two events on the oscillator: y1=sin t crosses 0 downward at pi;
# y2=cos t crosses -0.5 downward at 2pi/3 (terminal).
src3 = ("[t, y, te, ye, ie] = ode45ev(@(t,y) [y(2); -y(1)],"
        " [0 10], [0; 1], @(t,y) [y(1), 0, -1; y(2)+0.5, 1, -1]); ")
te = val(src3, "te").ravel()
ie = val(src3, "ie").ravel()
assert len(te) == 1 and ie[0] == 2
assert abs(te[0] - 2 * math.pi / 3) < 1e-9
# Dense evaluation without re-integration.
src4 = "[t, y, te, ye, ie, info] = ode45ev(@(t,y) -y, [0 2], 1," \
       " [], 'Dense', [0.5 1.5]); "
dy = val(src4, "info").data[0][0]["denseY"].ravel()
assert abs(dy[0] - math.exp(-0.5)) < 1e-9
assert abs(dy[1] - math.exp(-1.5)) < 1e-9
# Single-output sol struct works with deval.
src5 = "sol = ode45ev(@(t,y) -y, [0 2], 1, []); yq = deval(sol, 0.5); "
assert abs(num(src5, "yq") - math.exp(-0.5)) < 1e-4
# High order: oscillator over 20 periods stays accurate.
src6 = "[t, y] = ode45ev(@(t,y) [y(2); -y(1)], [0 40*pi], [0;1]," \
       " [], 'RelTol', 1e-11, 'AbsTol', 1e-13); "
y6 = val(src6, "y")[-1]
assert abs(y6[0]) < 1e-7 and abs(y6[1] - 1) < 1e-7
expect_error("[t,y] = ode45ev(@(t,y) -y, [0 1], 1, [],"
             " 'Dense', 2);")
expect_error("[t,y] = ode45ev(@(t,y) -y, [0 1], 1,"
             " @(t,y) [y(1) 1]);")
print("phase 377 ode45ev: all tests passed")
