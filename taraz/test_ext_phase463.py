#!/usr/bin/env python3
"""Phase 463 tests: fdmlaplace SOR + multigrid."""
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

# Manufactured Poisson: u = sin(pi x) sin(pi y),
# f = 2 pi^2 sin(pi x) sin(pi y), zero boundary.  Five-point error
# at h = 1/32 is about (pi^2 h^2 / 12) ~ 8e-4.
base = "fdmlaplace(32, 32, @(x, y) 2*pi^2*sin(pi*x)*sin(pi*y), [0 0 0 0]"
for method in ("sor", "multigrid"):
    src = f"[X, Y, U, info] = {base}, 'Method', '{method}'); "
    U = val(src, "U")
    X = val(src, "X")
    Y = val(src, "Y")
    err = max(abs(U[j, i] - math.sin(math.pi * X[j, i])
                  * math.sin(math.pi * Y[j, i]))
              for j in range(33) for i in range(33))
    assert err < 2e-3, (method, err)
    assert abs(num(src + "x = info.centerU;") - 1.0) < 2e-3
    assert bool(val(src + "x = info.converged;", "x")[0, 0]) is True
    assert num(src + "x = info.residual;") < 1e-9

# Multigrid needs far fewer iterations than SOR on the same grid,
# and its count barely grows under refinement (mesh independence).
src_sor = f"[X, Y, U, info] = {base}, 'Method', 'sor'); "
src_mg = f"[X, Y, U, info] = {base}, 'Method', 'multigrid'); "
it_sor = num(src_sor + "x = info.iterations;")
it_mg = num(src_mg + "x = info.iterations;")
assert it_mg < it_sor / 3, (it_mg, it_sor)
assert it_mg <= 20, it_mg
# Young omega for a 32x32 grid: 2/(1+sin(pi/32)) = 1.8215...
assert abs(num(src_sor + "x = info.omega;")
           - 2.0 / (1.0 + math.sin(math.pi / 32))) < 1e-9

# Laplace with top edge 1, others 0: by the four-rotation symmetry
# argument the centre value is exactly 1/4; maximum principle
# keeps 0 <= U <= 1.
src2 = ("[X, Y, U, info] = fdmlaplace(32, 32, 0, [0 0 0 1], "
        "'Method', 'multigrid'); ")
assert abs(num(src2 + "x = info.centerU;") - 0.25) < 2e-3
U2 = val(src2, "U")
assert U2.min() >= -1e-12 and U2.max() <= 1.0 + 1e-12
assert abs(U2[-1, 16] - 1.0) < 1e-15  # top edge midpoint

# Linear exact solution: u = x + 2y is harmonic; bc from its edge
# values is not constant per edge, so instead use u = const:
# f = 0 and all edges 5 gives U identically 5.
src3 = "[X, Y, U] = fdmlaplace(16, 16, 0, [5 5 5 5]); "
assert abs(val(src3, "U") - 5.0).max() < 1e-9

# Rectangular grid, SOR: -lap u = 1 torsion max ~0.073671 as in 462.
src4 = "[X, Y, U, info] = fdmlaplace(48, 48, 1, [0 0 0 0]); "
assert abs(num(src4 + "x = info.centerU;") - 0.073671) < 5e-4

expect_error("[X, Y, U] = fdmlaplace(3, 32, 0, [0 0 0 0]);")
expect_error("[X, Y, U] = fdmlaplace(32, 32, 0, [0 0 0]);")
expect_error("[X, Y, U] = fdmlaplace(30, 32, 0, [0 0 0 0], "
             "'Method', 'multigrid');")
expect_error("[X, Y, U] = fdmlaplace(32, 32, 0, [0 0 0 0], "
             "'Method', 'jacobi');")
expect_error("[X, Y, U] = fdmlaplace(32, 32, ones(3), [0 0 0 0]);")
print("phase 463 fdmlaplace: all tests passed")
