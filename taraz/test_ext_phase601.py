#!/usr/bin/env python3
"""Phase 601 tests: plotdata. Hand-computed expected values."""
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

# Zigzag: peaks at 2 and 4, valley at 3, arc = 4*sqrt(2), no trend.
src = "[data, info] = plotdata(0:4, [0 1 0 1 0]); "
assert list(val(src + "x = info.peakIdx;", "x")[0]) == [2, 4]
assert list(val(src + "x = info.valleyIdx;", "x")[0]) == [3]
assert abs(num(src + "x = info.arcLength;") - 4 * math.sqrt(2)) < 1e-12
assert abs(num(src + "x = info.slope;")) < 1e-12
assert list(val(src + "x = info.xTicks;", "x")[0]) == [0, 1, 2, 3, 4]
assert num(src + "x = info.segments;") == 1
# NaN breaks the line into two segments; segment ids mark the gap.
src = "[data, info] = plotdata(1:4, [1 NaN 2 3]); "
assert num(src + "x = info.segments;") == 2
assert list(val(src + "x = data(:, 3)';", "x")[0]) == [1, 0, 2, 2]
assert num(src + "x = info.nFinite;") == 3
# Perfect scatter line y = 2x + 1.
src = "[data, info] = plotdata(1:5, [3 5 7 9 11], 'Mode', 'scatter'); "
assert abs(num(src + "x = info.slope;") - 2) < 1e-12
assert abs(num(src + "x = info.intercept;") - 1) < 1e-12
assert abs(num(src + "x = info.corr;") - 1) < 1e-12
assert abs(num(src + "x = info.r2;") - 1) < 1e-12
# LTTB keeps endpoints and exactly MaxPoints points.
src = ("[data, info] = plotdata(0:99, sin(0:99), 'MaxPoints', 10); ")
kept = val(src + "x = info.keptIdx;", "x")[0]
assert len(kept) == 10 and kept[0] == 1 and kept[-1] == 100
assert all(kept[i] < kept[i + 1] for i in range(9))
expect_error("[d, i] = plotdata(1:3, [1 2]);")
expect_error("[d, i] = plotdata(1:3, [1 2 3], 'Mode', 'bar');")
expect_error("[d, i] = plotdata(1:3, [1 2 3], 'MaxPoints', 2);")
print("phase 601 plotdata: all tests passed")
