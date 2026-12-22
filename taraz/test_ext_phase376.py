#!/usr/bin/env python3
"""Phase 376 tests: pdepe2. Exact heat / manufactured solutions."""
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

# Heat eigenfunction sin(pi x) decays as exp(-pi^2 t).
src = ("[sol, info] = pdepe2(0, @(x,t,u,d) [1 d 0],"
       " @(x) sin(pi*x), @(xl,ul,xr,ur,t) [ul 0 ur 0],"
       " linspace(0,1,41), [0 0.1], 'RelTol', 1e-9); ")
sol = val(src, "sol")
assert sol.shape == (2, 41, 1)
assert abs(sol[1, 20, 0] - math.exp(-math.pi ** 2 * 0.1)) < 2e-3
assert abs(sol[1, 0, 0]) < 1e-12 and abs(sol[1, -1, 0]) < 1e-12
# Insulated ends: mass conserved, field relaxes to its mean 1.
src2 = ("[sol, info] = pdepe2(0, @(x,t,u,d) [1 d 0],"
        " @(x) 1 + 0.5*cos(pi*x), @(xl,ul,xr,ur,t) [0 1 0 1],"
        " linspace(0,1,41), [0 0.5], 'RelTol', 1e-9); ")
mass = val(src2, "info").data[0][0]["mass"].ravel()
assert abs(mass[0] - 1) < 1e-3
assert abs(mass[1] - mass[0]) < 1e-6
sol2 = val(src2, "sol")
assert abs(sol2[1, 20, 0] - 1) < 0.02
# Manufactured u=x^2 exp(-t): s = -(x^2+2) exp(-t), Dirichlet ends.
src3 = ("[sol, info] = pdepe2(0,"
        " @(x,t,u,d) [1 d -(x^2+2)*exp(-t)], @(x) x^2,"
        " @(xl,ul,xr,ur,t) [ul 0 ur-exp(-t) 0],"
        " linspace(0,1,41), [0 0.5], 'RelTol', 1e-9); ")
sol3 = val(src3, "sol")
assert abs(sol3[1, 20, 0] - 0.25 * math.exp(-0.5)) < 2e-3
assert abs(sol3[1, -1, 0] - math.exp(-0.5)) < 1e-10
# Cylindrical geometry m=1, insulated: mass int x u dx conserved.
src4 = ("[sol, info] = pdepe2(1, @(x,t,u,d) [1 d 0],"
        " @(x) 1 + 0.5*cos(pi*x), @(xl,ul,xr,ur,t) [0 1 0 1],"
        " linspace(0,1,41), [0 0.2], 'RelTol', 1e-9); ")
mass4 = val(src4, "info").data[0][0]["mass"].ravel()
assert abs(mass4[1] - mass4[0]) < 1e-6
expect_error("[sol] = pdepe2(3, @(x,t,u,d) [1 d 0], @(x) 0,"
             " @(xl,ul,xr,ur,t) [ul 0 ur 0], linspace(0,1,5),"
             " [0 1]);")
expect_error("[sol] = pdepe2(0, @(x,t,u,d) [0 d 0], @(x) 0,"
             " @(xl,ul,xr,ur,t) [ul 0 ur 0], linspace(0,1,5),"
             " [0 0.1]);")
print("phase 376 pdepe2: all tests passed")
