#!/usr/bin/env python3
"""Phase 448 tests: hospitalsim. Hand-computed expected values."""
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

# One clinician. Patient1 (class2) 0-5; then class1 patient3 jumps
# ahead of class2 patient2: patient3 5-6, patient2 6-11.
# Waits: 0, 5, 3. Class means: class1 = 3, class2 = 2.5.
src = "[tr, info] = hospitalsim([0 1 2], [5 5 1], [2 2 1], 1); "
assert list(val(src + "x = tr(:,3);", "x").ravel()) == [0, 6, 5]
assert list(val(src + "x = tr(:,4);", "x").ravel()) == [5, 11, 6]
assert list(val(src + "x = tr(:,5);", "x").ravel()) == [0, 5, 3]
assert num(src + "x = info.served;") == 3
assert num(src + "x = info.leftWithoutSeen;") == 0
assert abs(num(src + "x = info.meanWait;") - 8 / 3) < 1e-12
assert num(src + "x = info.meanWaitByClass(1);") == 3
assert num(src + "x = info.meanWaitByClass(2);") == 2.5
assert num(src + "x = info.utilization;") == 1     # busy 11 of 11
assert num(src + "x = info.maxWait;") == 5
# Patience [10 3 10]: patient2 arrives at 1, leaves at 4 unserved;
# patient3 (class1) still waits 3 and is served 5-6.
srcp = "[tr, info] = hospitalsim([0 1 2], [5 5 1], [2 2 1], 1, [10 3 10]); "
assert num(srcp + "x = info.served;") == 2
assert num(srcp + "x = info.leftWithoutSeen;") == 1
assert abs(num(srcp + "x = info.leftRate;") - 1 / 3) < 1e-12
assert list(val(srcp + "x = tr(:,6);", "x").ravel()) == [0, 1, 0]
assert math.isnan(num(srcp + "x = tr(2,3);"))
assert num(srcp + "x = tr(2,4);") == 4
# Two clinicians, simultaneous arrivals: class1 first, but both start
# at 0 anyway; third patient waits for the first free clinician at 4.
src2 = "[tr, info] = hospitalsim([0 0 0], [4 6 2], [2 1 2], 2); "
assert list(val(src2 + "x = tr(:,3);", "x").ravel()) == [0, 0, 4]
assert num(src2 + "x = info.makespan;") == 6
assert abs(num(src2 + "x = info.utilization;") - 12 / 12) < 1e-12
expect_error("[tr, info] = hospitalsim([0 1], [5], [1 1], 1);")
expect_error("[tr, info] = hospitalsim([0], [5], [0], 1);")
expect_error("[tr, info] = hospitalsim([0], [5], [1], 0);")
print("phase 448 hospitalsim: all tests passed")
