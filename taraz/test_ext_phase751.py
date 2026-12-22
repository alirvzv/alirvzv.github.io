#!/usr/bin/env python3
"""Phase 751 tests: countmin. Exact frequencies computed by hand."""
import math

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Stream: 1x2, 2x5, 3x1, 4x1. Estimates never under-count.
for mode in ("standard", "conservative"):
    src = f"out = countmin([1 2 2 3 2 1 2 4 2], 64, 5, 1, '{mode}'); "
    est = list(val(src + "x = out.estimates;")[0])
    for got, exact in zip(est, [2, 5, 1, 1]):
        assert got >= exact, (mode, got, exact)
        assert got <= exact + 2, (mode, got, exact)
    assert 2 in list(val(src + "x = out.heavyHitters;")[0])
# Error parameters: epsilon = e/64, delta = exp(-5), bound eps*N.
src = "out = countmin([1 2 2 3], 64, 5, 1); "
assert abs(val(src + "x = out.epsilon;")[0, 0] - math.e / 64) < 1e-12
assert abs(val(src + "x = out.delta;")[0, 0] - math.exp(-5)) < 1e-12
assert abs(val(src + "x = out.errorBound;")[0, 0]
           - math.e / 64 * 4) < 1e-12
# Single item repeated: exact.
src2 = "out = countmin(9*ones(1,50), 16, 4, 2, 'conservative'); "
assert val(src2 + "x = out.estimates;")[0, 0] == 50
# Conservative update never over-counts more than standard on the
# same stream (pointwise, a known property of the variant).
stream = " ".join(str((i * i) % 37) for i in range(500))
std = list(val(f"out = countmin([{stream}], 32, 4, 5, 'standard'); "
               "x = out.estimates;")[0])
con = list(val(f"out = countmin([{stream}], 32, 4, 5, "
               "'conservative'); x = out.estimates;")[0])
assert all(c <= s for c, s in zip(con, std))
expect_error("out = countmin([1 2], 64, 5, 1, 'aggressive');")
expect_error("out = countmin([1.5 2], 64, 5, 1);")
print("phase 751 countmin: all tests passed")
