#!/usr/bin/env python3
"""Phase 469 tests: reactorcstr steady states + stability."""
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

# Isothermal first-order CSTR: tau = V/q = 10, k = 0.1 (EaR = 0),
# conversion X = tau k/(1 + tau k) = 0.5, CA = 1 from CA0 = 2,
# T stays at the feed temperature, single stable state.
src = ("[Tss, info] = reactorcstr('V', 1, 'q', 0.1, 'CA0', 2, "
       "'T0', 300, 'k0', 0.1, 'EaR', 0); ")
assert num(src + "x = info.nSteady;") == 1
assert abs(num(src + "x = Tss;") - 300.0) < 1e-9
assert abs(num(src + "x = info.CA;") - 1.0) < 1e-12
assert abs(num(src + "x = info.conversion;") - 0.5) < 1e-12
assert bool(val(src + "x = info.stable;", "x")[0, 0]) is True
assert num(src + "x = info.maxEigenReal;") < 0
assert abs(num(src + "x = info.tau;") - 10.0) < 1e-12

# Exothermic multiplicity (classic ignition/extinction): three
# steady states, the middle one unstable, outer two stable.
src2 = ("[Tss, info] = reactorcstr('q', 0.01, 'CA0', 1, 'T0', 300, "
        "'k0', 2.55e10, 'EaR', 10000, 'dH', -800000, 'UA', 12); ")
assert num(src2 + "x = info.nSteady;") == 3
T = val(src2, "Tss").ravel()
assert T[0] < T[1] < T[2]
# Low state near feed temperature, ignited state well above it.
assert 300 < T[0] < 310, T
assert 320 < T[1] < 360, T
assert T[2] > 400, T
stable = val(src2 + "x = info.stable;", "x").ravel()
assert [bool(s) for s in stable] == [True, False, True]
eigs = val(src2 + "x = info.maxEigenReal;", "x").ravel()
assert eigs[0] < 0 and eigs[1] > 0 and eigs[2] < 0
# Conversions increase with temperature; ignited state nearly full.
conv = val(src2 + "x = info.conversion;", "x").ravel()
assert conv[0] < conv[1] < conv[2]
assert conv[2] > 0.99
assert conv[0] < 0.1
# Residuals of the energy balance at the reported roots.
res = val(src2 + "x = info.residual;", "x").ravel()
assert max(res) < 1e-9, res
# Independent residual check from the defining equations.
tau, beta, heat = 100.0, 12.0 / 4000.0, 800000.0 / 4000.0
for t in T:
    k = 2.55e10 * math.exp(-10000.0 / t)
    ca = 1.0 / (1.0 + tau * k)
    bal = (300.0 - t) / tau + heat * k * ca - beta * (t - 300.0)
    assert abs(bal) < 1e-9, (t, bal)

# Strong cooling removes multiplicity: UA large -> one low state.
src3 = ("[Tss, info] = reactorcstr('q', 0.01, 'CA0', 1, 'T0', 300, "
        "'k0', 2.55e10, 'EaR', 10000, 'dH', -800000, 'UA', 400); ")
assert num(src3 + "x = info.nSteady;") == 1
assert num(src3 + "x = Tss;") < 320

expect_error("[Tss, i] = reactorcstr('CA0', 1, 'T0', 300, "
             "'k0', 0.1, 'EaR', 0);")
expect_error("[Tss, i] = reactorcstr('q', -0.1, 'CA0', 1, "
             "'T0', 300, 'k0', 0.1, 'EaR', 0);")
expect_error("[Tss, i] = reactorcstr('q', 0.1, 'CA0', 1, "
             "'T0', -300, 'k0', 0.1, 'EaR', 0);")
expect_error("[Tss, i] = reactorcstr('q', 0.1, 'CA0', 1, "
             "'T0', 300, 'k0', 0.1, 'EaR', 0, 'bogus', 1);")
print("phase 469 reactorcstr: all tests passed")
