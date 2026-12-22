#!/usr/bin/env python3
"""Phase 604 tests: violinplot. Hand-computed expected values."""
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

# 1:20: median 10.5, q1 5.75, q3 15.25; KDE integrates to ~1;
# widest half-width is the default 0.4 and the polygon is closed
# and symmetric about x=1.
src = "[grid, info] = violinplot((1:20)'); "
assert abs(num(src + "x = info.stats(1, 5);") - 10.5) < 1e-12
assert abs(num(src + "x = info.stats(1, 4);") - 5.75) < 1e-12
assert abs(num(src + "x = info.stats(1, 6);") - 15.25) < 1e-12
area = num(src + "x = trapz(grid, info.density(:, 1));")
assert abs(area - 1) < 0.03
assert abs(num(src + "x = max(info.halfWidth(:, 1));") - 0.4) < 1e-12
poly = ("p = info.polygons{1}; ")
assert num(src + poly + "x = abs(p(1,1)-p(end,1)) + abs(p(1,2)-p(end,2));") < 1e-12
assert abs(num(src + poly + "x = max(p(:,1)) + min(p(:,1));") - 2) < 1e-9
# Two groups: centres 1 and 2, density has two columns, second
# group's median is 14.5 for 5:24.
src = "[grid, info] = violinplot([1:20; 5:24]'); "
assert list(val(src + "x = info.centers;", "x")[0]) == [1, 2]
assert num(src + "x = size(info.density, 2);") == 2
assert abs(num(src + "x = info.stats(2, 5);") - 14.5) < 1e-12
# Trim cuts the grid to the data range.
src = "[grid, info] = violinplot((1:20)', 'Trim', 1); "
assert abs(num(src + "x = grid(1);") - 1) < 1e-12
assert abs(num(src + "x = grid(end);") - 20) < 1e-12
# Explicit bandwidth is honoured.
src = "[grid, info] = violinplot((1:20)', 'Bandwidth', 2); "
assert abs(num(src + "x = info.stats(1, 9);") - 2) < 1e-12
expect_error("[g, i] = violinplot([5; 6], 'Width', 0.9);")
expect_error("[g, i] = violinplot([5]);")
print("phase 604 violinplot: all tests passed")
