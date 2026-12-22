#!/usr/bin/env python3
"""Phase 462 tests: fem2d. Manufactured solution + known torsion."""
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

# Manufactured: u = sin(pi x) sin(pi y), -lap u = 2 pi^2 sin sin.
src = ("[X, Y, U, info] = fem2d(0, 1, 0, 1, 32, 32, "
       "@(x, y) 2*pi^2*sin(pi*x)*sin(pi*y)); ")
U = val(src, "U")
X = val(src, "X")
Y = val(src, "Y")
assert U.shape == (33, 33)
exact = [[math.sin(math.pi * X[j, i]) * math.sin(math.pi * Y[j, i])
          for i in range(33)] for j in range(33)]
err = max(abs(U[j, i] - exact[j][i])
          for j in range(33) for i in range(33))
assert err < 4e-3, err
assert abs(num(src + "x = info.maxU;") - 1.0) < 4e-3
assert abs(num(src + "x = info.centerU;") - 1.0) < 4e-3
# Second-order convergence: the 16x16 error is about 4x larger.
src1 = ("[X, Y, U] = fem2d(0, 1, 0, 1, 16, 16, "
        "@(x, y) 2*pi^2*sin(pi*x)*sin(pi*y)); ")
U1 = val(src1, "U")
X1 = val(src1, "X")
Y1 = val(src1, "Y")
err1 = max(abs(U1[j, i] - math.sin(math.pi * X1[j, i])
               * math.sin(math.pi * Y1[j, i]))
           for j in range(17) for i in range(17))
assert 3.2 < err1 / err < 4.8, (err1, err)
assert num(src + "x = info.nElements;") == 2 * 32 * 32
assert num(src + "x = info.nNodes;") == 33 * 33
# Boundary exactly zero.
assert max(abs(U[0, :]).max(), abs(U[-1, :]).max(),
           abs(U[:, 0]).max(), abs(U[:, -1]).max()) == 0.0
# Symmetry u(x,y) = u(y,x).
assert abs(U - U.T).max() < 1e-10

# Torsion problem -lap u = 1 on the unit square, u=0 on boundary:
# published maximum u(1/2,1/2) = 0.073671... (series solution).
src2 = "[X, Y, U, info] = fem2d(0, 1, 0, 1, 48, 48, 1); "
assert abs(num(src2 + "x = info.centerU;") - 0.073671) < 5e-4
assert abs(num(src2 + "x = info.maxU;")
           - num(src2 + "x = info.centerU;")) < 1e-12

# Nonzero boundary, f = 0, c = 0: u is identically bc (harmonic
# with constant boundary data).
src3 = "[X, Y, U] = fem2d(0, 2, 0, 1, 10, 6, 0, 'bc', 3); "
U3 = val(src3, "U")
assert abs(U3 - 3.0).max() < 1e-10

# Reaction term shrinks the response: -lap u + 10u = 1 has a
# smaller maximum than the pure Poisson case on the same mesh.
src4 = "[X, Y, U, info] = fem2d(0, 1, 0, 1, 24, 24, 1, 'c', 10); "
src5 = "[X, Y, U, info] = fem2d(0, 1, 0, 1, 24, 24, 1); "
assert num(src4 + "x = info.maxU;") < num(src5 + "x = info.maxU;")
# Doubling k halves u when c = 0 (linearity).
src6 = "[X, Y, U, info] = fem2d(0, 1, 0, 1, 24, 24, 1, 'k', 2); "
assert abs(num(src6 + "x = info.maxU;")
           - 0.5 * num(src5 + "x = info.maxU;")) < 1e-12

# Nodal-matrix f agrees with the handle form.
src7 = ("[Xg, Yg] = meshgrid(linspace(0, 1, 17)); "
        "F = 2*pi^2*sin(pi*Xg).*sin(pi*Yg); "
        "[X, Y, U, info] = fem2d(0, 1, 0, 1, 16, 16, F); ")
# meshgrid row 1 is y=0, matching fem2d's convention.
assert abs(num(src7 + "x = info.maxU;") - 1.0) < 2e-2

expect_error("[X, Y, U] = fem2d(1, 0, 0, 1, 8, 8, 1);")
expect_error("[X, Y, U] = fem2d(0, 1, 0, 1, 1, 8, 1);")
expect_error("[X, Y, U] = fem2d(0, 1, 0, 1, 8, 8, 1, 'k', 0);")
expect_error("[X, Y, U] = fem2d(0, 1, 0, 1, 8, 8, ones(3));")
expect_error("[X, Y, U] = fem2d(0, 1, 0, 1, 8, 8);")
print("phase 462 fem2d: all tests passed")
