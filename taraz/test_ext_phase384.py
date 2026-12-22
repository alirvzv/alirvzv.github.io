#!/usr/bin/env python3
"""Phase 384 tests: wave1d. Exact standing wave / absorption."""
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

# Standing wave sin(pi x) cos(pi t): zero at t=0.5, -sin at t=1.
src = "[x, t, U] = wave1d(1, [0 1], 201, 0.5, 0.001," \
      " @(x) sin(pi*x), @(x) 0); "
assert max(abs(val(src, "U").ravel())) < 2e-3
src2 = "[x, t, U] = wave1d(1, [0 1], 201, 1, 0.001," \
       " @(x) sin(pi*x), @(x) 0); "
assert abs(val(src2, "U")[0, 100] + 1) < 2e-3
# Right-moving Gaussian pulse: Mur boundary absorbs it (energy
# leaves), Dirichlet reflects it (energy stays).
pulse = "@(x) exp(-((x-0.5)/0.05)^2)"
vel = "@(x) 2*(x-0.5)/0.0025*exp(-((x-0.5)/0.05)^2)"
src3 = f"[x, t, U, info] = wave1d(1, [0 1], 401, 1, 0.001," \
       f" {pulse}, {vel}, 'BC', 'mur'); "
e0 = num(src3 + "x = info.energy0;")
ef = num(src3 + "x = info.energyFinal;")
assert ef < 0.05 * e0
src4 = f"[x, t, U, info] = wave1d(1, [0 1], 401, 1, 0.001," \
       f" {pulse}, {vel}, 'BC', 'dirichlet'); "
assert num(src4 + "x = info.energyFinal;") > 0.5 * e0
# Neumann standing wave cos(pi x) cos(pi t).
src5 = "[x, t, U] = wave1d(1, [0 1], 201, 1, 0.001," \
       " @(x) cos(pi*x), @(x) 0, 'BC', 'neumann'); "
assert abs(val(src5, "U")[0, 0] + 1) < 5e-3
# Snapshots land in info.
src6 = "[x, t, U, info] = wave1d(1, [0 1], 101, 1, 0.002," \
       " @(x) sin(pi*x), @(x) 0, 'Snapshots', [0.5 1]); "
snaps = val(src6, "info").data[0][0]["snapshots"]
assert snaps.shape == (2, 101)
assert max(abs(snaps[0])) < 5e-3
expect_error("[x,t,U] = wave1d(1, [0 1], 101, 1, 0.1,"
             " @(x) sin(pi*x), @(x) 0);")
expect_error("[x,t,U] = wave1d(-1, [0 1], 101, 1, 0.001,"
             " @(x) sin(pi*x), @(x) 0);")
print("phase 384 wave1d: all tests passed")
