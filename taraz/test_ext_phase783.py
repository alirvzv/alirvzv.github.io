#!/usr/bin/env python3
"""Phase 783 tests: mertoncredit.

Constructed from known V=120, sigma_V=0.25, D=80, T=1, r=0.03:
equity value/volatility computed independently here; the solver
must recover V and sigma_V, and PD/spread must match the defining
formulas.  A distressed firm must show a far higher PD.
"""
import math

from mr import run_source, EvalError


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def run(E, sigma_e, D, T, r):
    env = run_source(
        f"[pd, info] = mertoncredit({E!r}, {sigma_e!r}, {D},"
        f" {T}, {r});").env
    return (float(env["pd"][0, 0].real),
            env["info"].data[0][0])


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


V, sigma_v, D, T, r = 120.0, 0.25, 80.0, 1.0, 0.03
d1 = (math.log(V / D) + (r + 0.5 * sigma_v ** 2) * T) \
    / (sigma_v * math.sqrt(T))
d2 = d1 - sigma_v * math.sqrt(T)
E = V * ncdf(d1) - D * math.exp(-r * T) * ncdf(d2)
sigma_e = (V / E) * ncdf(d1) * sigma_v
pd, info = run(E, sigma_e, D, T, r)
assert abs(field(info, "assetValue") - V) < 1e-6
assert abs(field(info, "assetVol") - sigma_v) < 1e-8
dd = (math.log(V / D) + (r - 0.5 * sigma_v ** 2) * T) \
    / (sigma_v * math.sqrt(T))
assert abs(field(info, "distanceToDefault") - dd) < 1e-8
assert abs(pd - ncdf(-dd)) < 1e-10
debt_value = V * ncdf(-d1) + D * math.exp(-r * T) * ncdf(d2)
assert abs(field(info, "debtValue") - debt_value) < 1e-6
spread = -math.log(debt_value / D) / T - r
assert abs(field(info, "creditSpread") - spread) < 1e-9
assert abs(field(info, "leverage") - D / V) < 1e-9
assert 0.0 < pd < 0.06  # DD = 1.617, N(-DD) = 0.0529
# Distressed: assets barely above debt, high asset vol.
V2, sv2 = 85.0, 0.45
d1 = (math.log(V2 / D) + (r + 0.5 * sv2 ** 2) * T) \
    / (sv2 * math.sqrt(T))
d2 = d1 - sv2 * math.sqrt(T)
E2 = V2 * ncdf(d1) - D * math.exp(-r * T) * ncdf(d2)
se2 = (V2 / E2) * ncdf(d1) * sv2
pd2, info2 = run(E2, se2, D, T, r)
assert abs(field(info2, "assetValue") - V2) < 1e-5
assert pd2 > 0.25, pd2
assert field(info2, "creditSpread") \
    > field(info, "creditSpread")
expect_error("[pd, info] = mertoncredit(-10, 0.4, 80, 1, 0.03);")
expect_error("[pd, info] = mertoncredit(40, 0, 80, 1, 0.03);")
expect_error("[pd, info] = mertoncredit(40, 0.4, 80, 0, 0.03);")
print("phase 783 mertoncredit: all tests passed")
