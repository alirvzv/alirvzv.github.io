#!/usr/bin/env python3
"""Phase 602 tests: histogram2. Hand-computed expected values."""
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

# [0 1 2 3] in 2 bins over [0,3]: edges 0/1.5/3, counts 2 and 2,
# density 2/(4*1.5) = 1/3 each, cumulative 0.5 then 1.
src = "[counts, info] = histogram2([0 1 2 3], 'Bins', 2); "
assert list(val(src + "x = counts;", "x")[0]) == [2, 2]
assert list(val(src + "x = info.edges;", "x")[0]) == [0, 1.5, 3]
assert abs(num(src + "x = info.density(1);") - 1 / 3) < 1e-12
assert list(val(src + "x = info.cumProb;", "x")[0]) == [0.5, 1.0]
assert abs(num(src + "x = info.mean;") - 1.5) < 1e-12
# KDE integrates to (nearly) one over its grid.
area = num(src + "x = trapz(info.kdeGrid, info.kdeDensity);")
assert abs(area - 1) < 0.02
# Explicit range: bins [0,1),[1,2]; the 3 is above, counted not binned.
src = "[counts, info] = histogram2([0 1 2 3], 'Bins', 2, 'Range', [0 2]); "
assert list(val(src + "x = counts;", "x")[0]) == [1, 2]
assert num(src + "x = info.nAbove;") == 1
assert num(src + "x = info.nBelow;") == 0
# Sturges for n=8: ceil(log2(8))+1 = 4 bins -> 5 edges.
src = "[counts, info] = histogram2(1:8, 'Method', 'sturges'); "
assert num(src + "x = numel(info.edges);") == 5
assert num(src + "x = sum(counts);") == 8
# 2-D: four corners, 2x2 bins, one each; density 1/(4*0.25) = 1.
src = "[counts, info] = histogram2([0 0 1 1], [0 1 0 1], 'Bins', 2); "
assert num(src + "x = sum(sum(counts));") == 4
assert num(src + "x = counts(1, 1);") == 1
assert abs(num(src + "x = info.density(2, 2);") - 1) < 1e-12
# NaN dropped and counted.
src = "[counts, info] = histogram2([1 2 NaN 4], 'Bins', 2); "
assert num(src + "x = info.nDropped;") == 1
assert num(src + "x = sum(counts);") == 3
expect_error("[c, i] = histogram2([1 2 3], 'Bins', 0);")
expect_error("[c, i] = histogram2([1 2 3], 'Method', 'rice');")
expect_error("[c, i] = histogram2([1 2], [1 2 3]);")
print("phase 602 histogram2: all tests passed")
