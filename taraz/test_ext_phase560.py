#!/usr/bin/env python3
"""Phase 560 tests: humanerror. Hand-computed expected values."""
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

# SPAR-H: base 0.01, PSF product 6 -> HEP = 0.06/(0.01*5+1)
# = 0.0571429; THERP moderate dependency (1+6p)/7 = 0.191837;
# error factor 3 bounds [0.0190476, 0.171429].
src = "[hep, info] = humanerror(0.01, [2 3], 'moderate', 3); "
assert abs(num(src + "x = info.psfProduct;") - 6) < 1e-12
assert abs(num(src + "x = info.adjustedHEP;") - 0.06/1.05) < 1e-12
assert abs(num(src + "x = hep;") - (1 + 6*(0.06/1.05))/7) < 1e-12
assert abs(num(src + "x = info.lowerBound;") - (0.06/1.05)/3) < 1e-12
assert abs(num(src + "x = info.upperBound;") - 3*(0.06/1.05)) < 1e-12
assert abs(num(src + "x = info.reliability;")
           - (1 - (1 + 6*(0.06/1.05))/7)) < 1e-12
# No dependency: conditional equals adjusted; complete: 1.
assert abs(num("[h, i] = humanerror(0.01, [2 3]); x = h;")
           - 0.06/1.05) < 1e-12
assert num("[h, i] = humanerror(0.01, [2 3], 'complete'); x = h;") == 1
# Huge PSF product stays below 1: 10/(0.01*999+1) = 0.9099.
assert abs(num("[h, i] = humanerror(0.01, 1000); x = h;")
           - 10/10.99) < 1e-12
expect_error("[h, i] = humanerror(1.5, [2 3]);")
expect_error("[h, i] = humanerror(0.01, [2 3], 'total');")
print("phase 560 humanerror: all tests passed")
