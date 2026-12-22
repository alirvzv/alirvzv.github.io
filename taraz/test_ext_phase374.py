#!/usr/bin/env python3
"""Phase 374 tests: bvpcoll. Exact BVP solutions."""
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

# y''=-y, y(0)=0, y(pi/2)=1 => y=sin x, y'=cos x.
src = "sol = bvpcoll(@(x,y) [y(2); -y(1)], @(ya,yb) [ya(1); yb(1)-1]," \
      " [0 pi/2], [0; 1], 'RelTol', 1e-10); "
x = val(src, "sol").data[0][0]["x"].ravel()
y = val(src, "sol").data[0][0]["y"]
yp = val(src, "sol").data[0][0]["yp"]
assert max(abs(y[0, i] - math.sin(x[i])) for i in range(len(x))) < 1e-8
assert max(abs(yp[0, i] - math.cos(x[i])) for i in range(len(x))) < 1e-7
assert num(src + "x = sol.residual;") < 1e-9
# y''=y, y(0)=1, y(1)=e => y=exp(x).
src2 = "sol = bvpcoll(@(x,y) [y(2); y(1)], @(ya,yb) [ya(1)-1;" \
       " yb(1)-exp(1)], [0 1], [1; 1], 'RelTol', 1e-10); "
x2 = val(src2, "sol").data[0][0]["x"].ravel()
y2 = val(src2, "sol").data[0][0]["y"]
assert max(abs(y2[0, i] - math.exp(x2[i]))
           for i in range(len(x2))) < 1e-8
# Nonlinear manufactured: y'' = -exp(y) ... use y=ln(2/(1+x^2))? That
# solves y''+exp(y)=0? y'=-2x/(1+x^2), y''=2(x^2-1)/(1+x^2)^2 and
# exp(y)=2/(1+x^2); sum is not zero. Instead Bratu on [0,1],
# y(0)=y(1)=0, lambda=1: known max y(0.5)=0.140539... (reference).
src3 = "sol = bvpcoll(@(x,y) [y(2); -exp(y(1))], @(ya,yb) [ya(1);" \
       " yb(1)], [0 1], [0; 0], 'RelTol', 1e-10); "
y3 = val(src3, "sol").data[0][0]["y"]
assert abs(max(y3[0]) - 0.140539) < 2e-4
assert abs(y3[0, 0]) < 1e-10 and abs(y3[0, -1]) < 1e-10
# Boundary layer: eps y'' + y' = 0, eps=0.05, y(0)=0, y(1)=1:
# exact (1-exp(-x/eps))/(1-exp(-1/eps)).
src4 = "sol = bvpcoll(@(x,y) [y(2); -y(2)/0.05], @(ya,yb) [ya(1);" \
       " yb(1)-1], [0 1], [0; 1], 'Mesh', 64, 'RelTol', 1e-8); "
x4 = val(src4, "sol").data[0][0]["x"].ravel()
y4 = val(src4, "sol").data[0][0]["y"]
exact = [(1 - math.exp(-v / 0.05)) / (1 - math.exp(-20)) for v in x4]
assert max(abs(y4[0, i] - exact[i]) for i in range(len(x4))) < 1e-5
expect_error("sol = bvpcoll(@(x,y) [y(2); -y(1)], @(ya,yb) ya(1),"
             " [0 1], [0; 1]);")
expect_error("sol = bvpcoll(@(x,y) [y(2); -y(1)],"
             " @(ya,yb) [ya(1); yb(1)], [1 1], [0; 1]);")
print("phase 374 bvpcoll: all tests passed")
