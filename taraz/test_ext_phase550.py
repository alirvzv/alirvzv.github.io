#!/usr/bin/env python3
"""Phase 550 tests: timestudy. Hand-computed expected values."""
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

# Means 11 and 21; rating 110 -> normal 12.1, 23.1; allowance 10%
# -> standard 13.31, 25.41, total 38.72.  s = 1 each element:
# required ceil((1.96/(0.05*11))^2) = ceil(12.70) = 13 and
# ceil((1.96/(0.05*21))^2) = ceil(3.48) = 4.
src = "[std, info] = timestudy([10 12 11; 20 22 21], 110, 0.1); "
assert abs(num(src + "x = std;") - 38.72) < 1e-9
assert abs(num(src + "x = info.totalNormal;") - 35.2) < 1e-9
req = val(src + "x = info.requiredCycles;", "x")
assert [float(v) for v in req[0]] == [13, 4]
assert bool(val(src + "x = info.adequate;", "x")[0, 0]) is False
# Single element vector, defaults rating 100 allowance 0.
assert abs(num("[s, i] = timestudy([5 5 5 5]); x = s;") - 5) < 1e-12
expect_error("[s, i] = timestudy([10 -1 11], 110, 0.1);")
expect_error("[s, i] = timestudy([10 12; 20 22], [100 100 100], 0.1);")
print("phase 550 timestudy: all tests passed")
