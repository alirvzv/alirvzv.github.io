#!/usr/bin/env python3
"""Phase 385 tests: burgers. Rankine-Hugoniot / exact travelling wave."""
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

# Inviscid shock uL=1, uR=0 from x=0.5: speed 0.5, at t=0.4 the
# shock sits at x=0.7 and the mass is 0.7.
src = "[x, t, U, info] = burgers(0, [0 1], 400, 0.4," \
      " @(x) 0.5*(1-sign(x-0.5)), 'BC', [1 0]); "
x = val(src, "x").ravel()
u = val(src, "U").ravel()
cross = [x[i] for i in range(len(x)) if u[i] > 0.5][-1]
assert abs(cross - 0.7) < 0.01
assert abs(num(src + "x = info.massFinal;") - 0.7) < 0.02
assert max(u) <= 1 + 1e-9 and min(u) >= -1e-9
# Rarefaction uL=0, uR=1: fan u=(x-0.5)/t, so u(0.7, 0.4)=0.5.
src2 = "[x, t, U] = burgers(0, [0 1], 400, 0.4," \
       " @(x) 0.5*(1+sign(x-0.5)), 'BC', [0 1]); "
x2 = val(src2, "x").ravel()
u2 = val(src2, "U").ravel()
i7 = min(range(len(x2)), key=lambda i: abs(x2[i] - 0.7))
assert abs(u2[i7] - 0.5) < 0.03
i5 = min(range(len(x2)), key=lambda i: abs(x2[i] - 0.5))
assert abs(u2[i5]) < 0.03
# Viscous travelling wave u=-tanh(10(x-0.5)), nu=0.05, is steady.
src3 = "[x, t, U] = burgers(0.05, [0 1], 400, 0.2," \
       " @(x) -tanh(10*(x-0.5)), 'BC', [1 -1]); "
x3 = val(src3, "x").ravel()
u3 = val(src3, "U").ravel()
exact = [-math.tanh(10 * (v - 0.5)) for v in x3]
assert max(abs(u3[i] - exact[i]) for i in range(len(x3))) < 0.03
# Periodic viscous decay: mass conserved, amplitude decays.
src4 = "[x, t, U, info] = burgers(0.01, [0 1], 400, 0.5," \
       " @(x) sin(2*pi*x)); "
assert abs(num(src4 + "x = info.massFinal;")) < 1e-9
assert num(src4 + "x = info.maxU;") < 0.95
assert num(src4 + "x = info.minU;") > -0.95
expect_error("[x,t,U] = burgers(-0.01, [0 1], 100, 0.1,"
             " @(x) sin(2*pi*x));")
expect_error("[x,t,U] = burgers(0.01, [0 1], 100, -0.1,"
             " @(x) sin(2*pi*x));")
print("phase 385 burgers: all tests passed")
