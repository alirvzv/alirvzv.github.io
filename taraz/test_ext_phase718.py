#!/usr/bin/env python3
"""Phase 718 tests: pathplan. Hand-computed expected values."""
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


# Empty 3x3 diagonal: cost 2*sqrt(2), three cells.
src = "[path, info] = pathplan(zeros(3), [1 1], [3 3]); "
assert abs(num(src + "x = info.cost;") - 2 * math.sqrt(2)) < 1e-12
assert num(src + "x = size(path, 1);") == 3
assert num(src + "x = path(1,1);") == 1
assert num(src + "x = path(end,2);") == 3
# No diagonals: Manhattan cost 4.
src2 = ("[path, info] = pathplan(zeros(3), [1 1], [3 3], "
        "'Diagonal', 0); ")
assert abs(num(src2 + "x = info.cost;") - 4) < 1e-12
# Wall with one gap: column 3 blocked except row 5.  From (3,1) to
# (3,5) the route must dip to row 5: (3,1)->(4,2)->(5,3)->(4,4)->
# (3,5), four diagonal steps, cost 4*sqrt(2), and corner cutting is
# legal here because the side cells (4,3)? (4,3) is blocked, so
# (4,2)->(5,3) cuts the corner of (4,3) and is forbidden; the true
# optimum is (3,1)->(4,2)->(5,2)->(5,3)->(5,4)->(4,5)->(3,5):
# sqrt2 + 1 + 1 + 1 + sqrt2 + 1 = 4 + 2*sqrt2.  Any shorter-looking
# route would have to cross column 3 above row 5.
src3 = ("g = zeros(5); g(1:4, 3) = 1; "
        "[path, info] = pathplan(g, [3 1], [3 5]); ")
assert abs(num(src3 + "x = info.cost;") - (4 + 2 * math.sqrt(2))) < 1e-9
# Fully walled goal: no path, success false, cost Inf.
src4 = ("g = zeros(3); g(:, 2) = 1; "
        "[path, info] = pathplan(g, [2 1], [2 3]); ")
assert bool(val(src4 + "x = info.success;", "x")[0, 0]) is False
assert num(src4 + "x = size(path, 1);") == 0
assert math.isinf(num(src4 + "x = info.cost;"))
# RRT on an open 10x10 grid, seeded: reaches the goal exactly and
# the path is at least the straight-line distance 9*sqrt(2).
src5 = ("[path, info] = pathplan(zeros(10), [1 1], [10 10], "
        "'Method', 'rrt', 'Seed', 7); ")
assert bool(val(src5 + "x = info.success;", "x")[0, 0]) is True
assert abs(num(src5 + "x = path(end,1);") - 10) < 1e-12
assert abs(num(src5 + "x = path(1,2);") - 1) < 1e-12
assert num(src5 + "x = info.cost;") >= 9 * math.sqrt(2) - 1e-9
# RRT around a wall still succeeds with the same seed discipline.
src6 = ("g = zeros(10); g(1:8, 5) = 1; "
        "[path, info] = pathplan(g, [5 1], [5 10], "
        "'Method', 'rrt', 'Seed', 3, 'MaxIter', 5000); ")
assert bool(val(src6 + "x = info.success;", "x")[0, 0]) is True
expect_error("pathplan(ones(3), [1 1], [3 3]);")
expect_error("pathplan(zeros(3), [1 1], [4 3]);")
expect_error("pathplan(zeros(3), [1 1], [3 3], 'Method', 'dfs');")
print("phase 718 pathplan: all tests passed")
