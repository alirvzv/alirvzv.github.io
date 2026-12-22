#!/usr/bin/env python3
"""Phase 605 tests: heatmapdata. Hand-computed expected values."""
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

# Row shares: [1 3; 2 2] -> rows [0.25 0.75] and [0.5 0.5].
src = "[Zout, info] = heatmapdata([1 3; 2 2], 'Normalize', 'row'); "
assert abs(num(src + "x = Zout(1, 2);") - 0.75) < 1e-12
assert abs(num(src + "x = sum(Zout(2, :));") - 1) < 1e-12
# Global shares sum to one; column shares sum to one per column.
src = "[Zout, info] = heatmapdata([1 3; 2 2], 'Normalize', 'global'); "
assert abs(num(src + "x = sum(sum(Zout));") - 1) < 1e-12
src = "[Zout, info] = heatmapdata([1 3; 2 2], 'Normalize', 'col'); "
assert abs(num(src + "x = sum(Zout(:, 1));") - 1) < 1e-12
assert abs(num(src + "x = Zout(1, 1);") - 1 / 3) < 1e-12
# Row z-scores have zero row means.
src = "[Zout, info] = heatmapdata([1 3 5; 2 2 8], 'Normalize', 'zscore-row'); "
assert abs(num(src + "x = mean(Zout(1, :));")) < 1e-12
# Clustering puts the two near-identical rows adjacent.
src = "[Zout, info] = heatmapdata([0 0; 10 10; 0.1 0.1], 'Cluster', 1); "
order = list(val(src + "x = info.rowOrder;", "x")[0])
assert abs(order.index(1) - order.index(3)) == 1
assert num(src + "x = size(info.rowMerges, 1);") == 2
# First merge joins the closest pair at distance sqrt(2)*0.1.
assert abs(num(src + "x = info.rowMerges(1, 3);")
           - 0.1 * 2 ** 0.5) < 1e-9
# Explicit 0/100 percentiles give exact min/max color limits;
# a diverging range centres the midpoint at zero.
src = ("[Zout, info] = heatmapdata([-5 5; 0 1], "
       "'ColorPercentiles', [0 100]); ")
assert list(val(src + "x = info.colorLim;", "x")[0]) == [-5, 5]
assert num(src + "x = info.midpoint;") == 0
# Missing cells counted.
src = "[Zout, info] = heatmapdata([1 NaN; 3 4]); "
assert num(src + "x = info.nMissing;") == 1
expect_error("[z, i] = heatmapdata([1 2], 'Normalize', 'diag');")
expect_error("[z, i] = heatmapdata([NaN NaN]);")
print("phase 605 heatmapdata: all tests passed")
