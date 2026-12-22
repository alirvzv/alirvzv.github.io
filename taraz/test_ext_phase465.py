#!/usr/bin/env python3
"""Phase 465 tests: boundarylayer vs the classic Blasius table."""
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

src = "[eta, fp, info] = boundarylayer(1e5); "
# Classic constants (Blasius / Schlichting table).
assert abs(num(src + "x = info.fpp0;") - 0.332057) < 1e-5
assert abs(num(src + "x = info.deltaStarCoef;") - 1.7208) < 1e-3
assert abs(num(src + "x = info.thetaCoef;") - 0.6641) < 1e-3
assert abs(num(src + "x = info.cfCoef;") - 0.6641) < 1e-3
assert abs(num(src + "x = info.eta99;") - 4.91) < 0.02
# Shape factor H = delta*/theta = 2.59 for Blasius.
assert abs(num(src + "x = info.shapeFactor;") - 2.59) < 0.01
# At Re = 1e5: cf = 0.6641/sqrt(1e5) = 0.002100.
assert abs(num(src + "x = info.cf;")
           - 0.6641 / math.sqrt(1e5)) < 1e-6
assert abs(num(src + "x = info.delta99OverX;")
           - 4.91 / math.sqrt(1e5)) < 1e-4

# Profile values from the published table:
# eta:    0      1       2       3       4       5
# f'(eta) 0      0.32979 0.62977 0.84605 0.95552 0.99154
eta = val(src, "eta").ravel()
fp = val(src, "fp").ravel()
assert eta[0] == 0.0 and fp[0] == 0.0
table = {1.0: 0.32979, 2.0: 0.62977, 3.0: 0.84605,
         4.0: 0.95552, 5.0: 0.99154}
for e, want in table.items():
    i = min(range(len(eta)), key=lambda k: abs(eta[k] - e))
    assert abs(eta[i] - e) < 1e-9
    assert abs(fp[i] - want) < 2e-4, (e, fp[i], want)
# Monotone, bounded by 1, and essentially 1 at the edge.
assert all(fp[i] <= fp[i + 1] + 1e-12 for i in range(len(fp) - 1))
assert fp[-1] > 0.999999

# Without Re the coefficients still come out; Re fields are NaN.
src2 = "[eta, fp, info] = boundarylayer(); "
assert abs(num(src2 + "x = info.fpp0;") - 0.332057) < 1e-5
assert math.isnan(num(src2 + "x = info.cf;"))

# cf scales as 1/sqrt(Re): quadrupling Re halves cf.
src3 = "[eta, fp, info] = boundarylayer(4e5); "
assert abs(num(src3 + "x = info.cf;")
           - 0.5 * num(src + "x = info.cf;")) < 1e-9

expect_error("[eta, fp] = boundarylayer(-100);")
expect_error("[eta, fp] = boundarylayer(1e5, 3);")
expect_error("[eta, fp] = boundarylayer(1e5, 10, 2);")
print("phase 465 boundarylayer: all tests passed")
