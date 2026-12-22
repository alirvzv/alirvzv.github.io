#!/usr/bin/env python3
"""Phase 529 tests: fmea2. Hand-computed / reference values."""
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

# RPNs 108, 90, 112; ranks 2,3,1; severity gate flags mode 1 (S=9)
# and threshold 100 flags modes 1 and 3.
src = "[tbl, info] = fmea2([9 3 4; 5 6 3; 7 2 8]); "
assert list(val(src + "x = tbl;", "x")[:, 3]) == [108, 90, 112]
assert list(val(src + "x = tbl;", "x")[:, 6]) == [2, 3, 1]
assert list(val(src + "x = tbl;", "x")[:, 8]) == [1, 0, 1]
assert num(src + "x = info.topMode;") == 3
assert num(src + "x = info.actionCount;") == 2
assert num(src + "x = info.severityGateCount;") == 1
assert abs(num(src + "x = info.totalRPN;") - 310) < 1e-12
# Equal-weight geometric RPN: (RPN/1000)^(1/3)*1000.
assert abs(num(src + "x = tbl(1,6);") - 476.22) < 0.1
# Criticality S*O: 27, 30, 14.
assert list(val(src + "x = tbl;", "x")[:, 4]) == [27, 30, 14]
# Uncertainty: expected RPN near RPN, pOver in [0,1], mode 3 > mode 2.
tbl = val(src + "x = tbl;", "x")
assert all(0 <= tbl[i, 10] <= 1 for i in range(3))
assert tbl[2, 10] > tbl[1, 10]
# Duplicate RPN profiles: (2,6,5) and (3,4,5) both 60.
srcd = "[tbl, info] = fmea2([2 6 5; 3 4 5; 1 1 1]); "
assert num(srcd + "x = info.duplicateRpnProfiles;") == 1
# Residual after actions: 108->36 etc.
srcr = "[tbl, info] = fmea2([9 3 4 9 1 2; 5 6 3 5 2 3]); "
assert abs(num(srcr + "x = tbl(1,12);") - 18) < 1e-12
assert abs(num(srcr + "x = info.reductionPct;")
           - 100 * (1 - 48 / 198)) < 1e-9
expect_error("[t, i] = fmea2([11 3 4]);")
expect_error("[t, i] = fmea2([9 3]);")
expect_error("[t, i] = fmea2([9 3 4], 'Weights', [1 1]);")
print("phase 529 fmea2: all tests passed")
