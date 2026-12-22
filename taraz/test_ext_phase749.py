#!/usr/bin/env python3
"""Phase 749 tests: sketching. Exact frequencies computed by hand."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Stream: 1x2, 2x5, 3x1, 4x1 (N=9). Wide sketch: estimates near exact.
src = "out = sketching([1 2 2 3 2 1 2 4 2], 256, 9, 1); "
est = list(val(src + "x = out.estimates;")[0])
assert list(val(src + "x = out.items;")[0]) == [1, 2, 3, 4]
for got, exact in zip(est, [2, 5, 1, 1]):
    assert abs(got - exact) <= 1, (got, exact)
# Heavy hitter threshold N/10=0.9: item 2 must be reported.
assert 2 in list(val(src + "x = out.heavyHitters;")[0])
assert val(src + "x = out.streamLength;")[0, 0] == 9
assert val(src + "x = out.sketchCells;")[0, 0] == 256 * 9
# F2 exact = 4+25+1+1 = 31; AMS estimate within a factor of 2.5.
f2 = val(src + "x = out.f2Estimate;")[0, 0]
assert 31 / 2.5 < f2 < 31 * 2.5, f2
# Single repeated item: estimate and F2 are exact (no collisions
# possible in sign structure: every counter is +-100, median 100).
src2 = "out = sketching(7*ones(1,100), 64, 7, 3); "
assert val(src2 + "x = out.estimates;")[0, 0] == 100
assert val(src2 + "x = out.f2Estimate;")[0, 0] == 10000
# Determinism: same seed, same estimates.
a = list(val(src + "x = out.estimates;")[0])
b = list(val(src + "x = out.estimates;")[0])
assert a == b
expect_error("out = sketching([1 -2 3], 64, 5, 1);")
expect_error("out = sketching([1 2], 1, 5, 1);")
expect_error("out = sketching([], 64, 5, 1);")
print("phase 749 sketching: all tests passed")
