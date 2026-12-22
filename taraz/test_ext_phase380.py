#!/usr/bin/env python3
"""Phase 380 tests: delaydde. Exact first-interval / equilibrium."""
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

# Two nodes, W=[0 .5;.5 0], tau=1, history [1;0], f=-y+s.
# On [0,1]: y1=exp(-t), y2=0.5(1-exp(-t)).
src = "[t, Y] = delaydde(@(t,y,s) -y+s, [0 0.5; 0.5 0], 1, [0 1]," \
      " [1; 0], [1; 0], 'RelTol', 1e-10, 'AbsTol', 1e-12); "
y = val(src, "Y")[-1]
assert abs(y[0] - math.exp(-1)) < 1e-8
assert abs(y[1] - 0.5 * (1 - math.exp(-1))) < 1e-8
# Synchronised equilibrium stays put: W row sums 1, f=-y+s, y=1.
src2 = "[t, Y] = delaydde(@(t,y,s) -y+s, [0 1; 1 0], 0.5, [0 5]," \
       " [1; 1], [1; 1]); "
assert abs(val(src2, "Y")[-1, 0] - 1) < 1e-9
assert abs(val(src2, "Y")[-1, 1] - 1) < 1e-9
# No coupling: independent decays at node rates via s=0 and f=-2y.
src3 = "[t, Y] = delaydde(@(t,y,s) -2*y+s, [0 0; 0 0], 1, [0 1]," \
       " [1; 2], [1; 2], 'RelTol', 1e-10); "
y3 = val(src3, "Y")[-1]
assert abs(y3[0] - math.exp(-2)) < 1e-8
assert abs(y3[1] - 2 * math.exp(-2)) < 1e-8
# Delay matrix with distinct edge delays runs; ring of 3 nodes with
# diffusive coupling synchronises (spread shrinks).
src4 = ("[t, Y] = delaydde(@(t,y,s) -y+s,"
        " [0 0.5 0.5; 0.5 0 0.5; 0.5 0.5 0],"
        " [0 0.3 0.6; 0.6 0 0.3; 0.3 0.6 0], [0 20],"
        " [1; 0; -1], [1; 0; -1], 'RelTol', 1e-8); ")
y4 = val(src4, "Y")[-1]
assert max(y4) - min(y4) < 0.05
expect_error("[t,Y] = delaydde(@(t,y,s) -y+s, [0 1 0; 1 0 0], 1,"
             " [0 1], [1; 0], [1; 0]);")
expect_error("[t,Y] = delaydde(@(t,y,s) -y+s, [0 1; 1 0], -1,"
             " [0 1], [1; 0], [1; 0]);")
print("phase 380 delaydde: all tests passed")
