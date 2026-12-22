#!/usr/bin/env python3
"""Phase 806 tests: solarpv.

Ideal diode (Rs = 0, Rsh = Inf, n = 1, Ns = 60) has closed-form
Voc = a ln(IL/I0 + 1) with a = Ns k T, Isc = IL, and the MPP is
recomputed here by an independent ternary search on the analytic
I(V).  The default module is checked for physical ranges and the
temperature/irradiance directions.
"""
import math

from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


curve, info = run(
    "[curve, info] = solarpv(1000, 25, [9 1e-10 0 Inf 1 60]);",
    "curve")
a_v = 60 * 8.617333e-5 * 298.15
voc = a_v * math.log(9 / 1e-10 + 1)
assert abs(field(info, "voc") - voc) < 1e-9
assert abs(field(info, "isc") - 9) < 1e-12


def power(v):
    return v * (9 + 1e-10 - 1e-10 * math.exp(v / a_v))


lo, hi = 0.0, voc
for _ in range(300):
    m1 = lo + (hi - lo) / 3
    m2 = hi - (hi - lo) / 3
    if power(m1) < power(m2):
        lo = m1
    else:
        hi = m2
assert abs(field(info, "pmpp") - power(0.5 * (lo + hi))) < 1e-6
assert abs(field(info, "vmpp") - 0.5 * (lo + hi)) < 1e-6
ff = field(info, "fillFactor")
assert 0.8 < ff < 0.9
assert curve.shape == (101, 3)
assert abs(curve[0, 1] - 9) < 1e-12
assert abs(curve[-1, 0] - voc) < 1e-9
assert curve[-1, 1] < 1e-6
# Default module at STC: plausible 60-cell values.
curve, info = run("[curve, info] = solarpv(1000, 25);", "curve")
assert 38 < field(info, "voc") < 42
assert 9 < field(info, "isc") < 10
assert 250 < field(info, "pmpp") < 330
assert 0.7 < field(info, "fillFactor") < 0.85
pmpp25 = field(info, "pmpp")
# Hotter cell: less power, lower Voc.  Half sun: half Isc.
_, hot = run("[curve, info] = solarpv(1000, 50);", "curve")
assert field(hot, "pmpp") < pmpp25
assert field(hot, "voc") < field(info, "voc")
_, half = run("[curve, info] = solarpv(500, 25);", "curve")
assert abs(field(half, "isc") - field(info, "isc") / 2) < 0.01
assert field(half, "pmpp") < 0.55 * pmpp25
# Night: everything zero, no error.
_, night = run("[curve, info] = solarpv(0, 25);", "curve")
assert field(night, "pmpp") == 0
expect_error("[c, i] = solarpv(-100, 25);")
expect_error("[c, i] = solarpv(1000, 25, [9 1e-10 0 200 5 60]);")
expect_error("[c, i] = solarpv(1000, 200);")
print("phase 806 solarpv: all tests passed")
