#!/usr/bin/env python3
"""Phase 461 tests: fem1d. Hand-computed / manufactured solutions."""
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

# -u'' = 2, u(0)=u(1)=0  ->  u = x(1-x), nodally exact for P1 FEM.
src = "[gx, u, info] = fem1d(0, 1, 10, 1, 0, 2, 0, 0); "
u = val(src, "u").ravel()
gx = val(src, "gx").ravel()
assert len(u) == 11 and abs(gx[0]) < 1e-15 and abs(gx[-1] - 1) < 1e-15
assert max(abs(u - gx * (1 - gx))) < 1e-12
assert abs(num(src + "x = info.maxU;") - 0.25) < 1e-12
assert abs(num(src + "x = info.h;") - 0.1) < 1e-15
# Flux -u' at the ends: u' = 1-2x, so flux(0) = -1, flux(1) = +1;
# element-constant flux approximates with O(h): first element slope
# (u1-u0)/h = 0.9 exactly for u=x(1-x), h=0.1.
assert abs(num(src + "x = info.fluxLeft;") + 0.9) < 1e-12
assert abs(num(src + "x = info.fluxRight;") - 0.9) < 1e-12

# Manufactured: u = sin(pi x), -u'' = pi^2 sin(pi x), via handle.
src2 = ("[gx, u] = fem1d(0, 1, 80, 1, 0, "
        "@(t) pi^2*sin(pi*t), 0, 0); ")
u2 = val(src2, "u").ravel()
gx2 = val(src2, "gx").ravel()
err = max(abs(u2 - [math.sin(math.pi * t) for t in gx2]))
assert err < 5e-4, err
# Second-order convergence: halving h quarters the error.
src3 = ("[gx, u] = fem1d(0, 1, 40, 1, 0, "
        "@(t) pi^2*sin(pi*t), 0, 0); ")
u3 = val(src3, "u").ravel()
gx3 = val(src3, "gx").ravel()
err3 = max(abs(u3 - [math.sin(math.pi * t) for t in gx3]))
assert 3.0 < err3 / err < 5.5, (err3, err)

# Reaction term: -u'' + u = 0, u(0)=0, u(1)=1 -> u = sinh(x)/sinh(1).
src4 = "[gx, u] = fem1d(0, 1, 100, 1, 1, 0, 0, 1); "
u4 = val(src4, "u").ravel()
gx4 = val(src4, "gx").ravel()
exact4 = [math.sinh(t) / math.sinh(1.0) for t in gx4]
assert max(abs(u4 - exact4)) < 1e-4
assert abs(u4[-1] - 1.0) < 1e-15

# Variable k via nodal vector: -( (1+x) u' )' = 0, u(0)=0, u(1)=1
# -> u = ln(1+x)/ln 2.
src5 = ("kv = 1 + linspace(0, 1, 201)'; "
        "[gx, u] = fem1d(0, 1, 200, kv, 0, 0, 0, 1); ")
u5 = val(src5, "u").ravel()
gx5 = val(src5, "gx").ravel()
exact5 = [math.log1p(t) / math.log(2.0) for t in gx5]
assert max(abs(u5 - exact5)) < 1e-4
# Constant flux -k u' = -1/ln 2 everywhere.
assert abs(num(src5 + "[gx, u, info] = fem1d(0, 1, 200, kv, 0, 0, 0, 1);"
               " x = info.fluxLeft;") + 1.0 / math.log(2.0)) < 1e-3

expect_error("[gx, u] = fem1d(1, 0, 10, 1, 0, 2, 0, 0);")
expect_error("[gx, u] = fem1d(0, 1, 1, 1, 0, 2, 0, 0);")
expect_error("[gx, u] = fem1d(0, 1, 10, -1, 0, 2, 0, 0);")
expect_error("[gx, u] = fem1d(0, 1, 10, 1, -1, 2, 0, 0);")
expect_error("[gx, u] = fem1d(0, 1, 10, 1, 0, [1 2 3], 0, 0);")
expect_error("[gx, u] = fem1d(0, 1, 10, 1, 0, 2, 0);")
print("phase 461 fem1d: all tests passed")
