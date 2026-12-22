#!/usr/bin/env python3
"""Phase 532 tests: irr2. Hand-computed expected values."""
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

# Classic two-root flow: -100 + 230x - 132x^2 = 0 at x = 10/11, 5/6,
# i.e. IRRs exactly 10% and 20%.
src = "[roots, info] = irr2([-100 230 -132]); "
roots = val(src + "x = roots;", "x").ravel()
assert len(roots) == 2
assert abs(roots[0] - 0.10) < 1e-10
assert abs(roots[1] - 0.20) < 1e-10
assert num(src + "x = info.rootCount;") == 2
assert num(src + "x = info.signChanges;") == 2
assert bool(val(src + "x = info.isUnique;", "x")[0, 0]) is False
# Single root: -1000 + 600x + 600x^2 = 0 -> x = (-600+sqrt(360000+
# 2400000))/1200, r = 1/x - 1.
import math
x = (-600 + math.sqrt(360000 + 2400000)) / 1200
src = "[roots, info] = irr2([-1000 600 600]); "
roots = val(src + "x = roots;", "x").ravel()
assert len(roots) == 1 and abs(roots[0] - (1 / x - 1)) < 1e-10
assert bool(val(src + "x = info.isUnique;", "x")[0, 0]) is True
# No real root despite two sign changes: -100 + 200x - 150x^2 < 0
# for all x (maximum -33.3 at x = 2/3).  Empty roots, MIRR still set.
src = "[roots, info] = irr2([-100 200 -150]); "
assert val(src + "x = roots;", "x").size == 0
assert num(src + "x = info.rootCount;") == 0
# MIRR hand value: FV positives at 12% = 300*1.12^2 + 400*1.12 + 500
# = 1324.32; PV negatives at 10% = 1000; MIRR = 1.32432^(1/3) - 1.
src = "[roots, info] = irr2([-1000 300 400 500], 0.1, 0.12); "
assert abs(num(src + "x = info.mirr;")
           - ((1324.32 / 1000) ** (1 / 3) - 1)) < 1e-9
# MIRR with a later negative flow discounted at finance rate:
# PVneg = 1000 + 200/1.1^2, FVpos = 1500 (already in final period).
src = "[roots, info] = irr2([-1000 0 -200 1500], 0.1, 0.1); "
expected = (1500 / (1000 + 200 / 1.21)) ** (1 / 3) - 1
assert abs(num(src + "x = info.mirr;") - expected) < 1e-9
# Leading zero shifts time, root unchanged: 0, -100, 150 -> r = 50%.
src = "[roots, info] = irr2([0 -100 150]); x = roots;"
roots = val(src, "x").ravel()
assert len(roots) == 1 and abs(roots[0] - 0.5) < 1e-10
expect_error("[roots, info] = irr2([100 200 300]);")
expect_error("[roots, info] = irr2([-100 200], -1, 0.1);")
print("phase 532 irr2: all tests passed")
