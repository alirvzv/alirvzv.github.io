#!/usr/bin/env python3
"""Phase 464 tests: spectralmethod Chebyshev collocation."""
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

# u = sin(pi x): u'' = -pi^2 sin(pi x).  Spectral accuracy: n = 24
# should be at rounding level, far beyond any fixed-order scheme.
src = ("[gx, u, info] = spectralmethod(24, 0, 0, "
       "@(t) -pi^2*sin(pi*t), 0, 1, 0, 0); ")
u = val(src, "u").ravel()
gx = val(src, "gx").ravel()
assert len(u) == 25 and gx[0] == 0.0 and gx[-1] == 1.0
assert all(gx[i] < gx[i + 1] for i in range(24))
err = max(abs(u[i] - math.sin(math.pi * gx[i])) for i in range(25))
assert err < 1e-10, err
assert num(src + "x = info.residual;") < 1e-8
assert num(src + "x = info.coefTail;") < 1e-10
assert abs(num(src + "x = info.maxU;") - 1.0) < 1e-10

# Convection-reaction manufactured: u = exp(x) on [0,1],
# u'' - u' + u = exp(x) (since u''=u'=u=exp(x): 1-1+1 = 1).
src2 = ("[gx, u] = spectralmethod(20, -1, 1, @(t) exp(t), "
        "0, 1, 1, exp(1)); ")
u2 = val(src2, "u").ravel()
gx2 = val(src2, "gx").ravel()
err2 = max(abs(u2[i] - math.exp(gx2[i])) for i in range(21))
assert err2 < 1e-11, err2

# Variable coefficients: u = x^3 - x on [-1, 1] (u(-1)=u(1)=0),
# u' = 3x^2-1, u'' = 6x; take p = x, q = 1:
# f = 6x + x(3x^2-1) + (x^3-x) = 4x^3 + 4x.  A cubic is resolved
# exactly by any n >= 3.
src3 = ("[gx, u] = spectralmethod(8, @(t) t, 1, "
        "@(t) 4*t^3 + 4*t, -1, 1, 0, 0); ")
u3 = val(src3, "u").ravel()
gx3 = val(src3, "gx").ravel()
err3 = max(abs(u3[i] - (gx3[i] ** 3 - gx3[i])) for i in range(9))
assert err3 < 1e-12, err3

# Boundary layer problem u'' - 100u = 0... exact solution with
# u(0)=0, u(1)=1 is sinh(10x)/sinh(10); n = 64 resolves it.
src4 = "[gx, u, info] = spectralmethod(64, 0, -100, 0, 0, 1, 0, 1); "
u4 = val(src4, "u").ravel()
gx4 = val(src4, "gx").ravel()
err4 = max(abs(u4[i] - math.sinh(10 * gx4[i]) / math.sinh(10))
           for i in range(65))
assert err4 < 1e-8, err4
assert abs(u4[-1] - 1.0) < 1e-14 and abs(u4[0]) < 1e-14

# Spectral convergence: error drops by orders of magnitude when n
# grows, unlike algebraic schemes.
def err_n(n):
    s = (f"[gx, u] = spectralmethod({n}, 0, 0, "
         "@(t) -pi^2*sin(pi*t), 0, 1, 0, 0); ")
    uu = val(s, "u").ravel()
    gg = val(s, "gx").ravel()
    return max(abs(uu[i] - math.sin(math.pi * gg[i]))
               for i in range(n + 1))

e8, e16 = err_n(8), err_n(16)
assert e16 < e8 / 1000, (e8, e16)

expect_error("[gx, u] = spectralmethod(3, 0, 0, 0, 0, 1, 0, 0);")
expect_error("[gx, u] = spectralmethod(16, 0, 0, 0, 1, 0, 0, 0);")
expect_error("[gx, u] = spectralmethod(16, 0, 0, [1 2], 0, 1, 0, 0);")
expect_error("[gx, u] = spectralmethod(16, 0, 0, 0, 0, 1, 0);")
print("phase 464 spectralmethod: all tests passed")
