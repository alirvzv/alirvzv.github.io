#!/usr/bin/env python3
"""Phase 530 tests: qfd. Hand-computed / reference values."""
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

# w=[5 3 4], R columns: abs importance 58, 44, 54 (total 156);
# relative 37.18%, ranks 1,3,2.
src = "[tbl, info] = qfd([5 3 4], [9 1 3; 3 9 1; 1 3 9]); "
tbl = val(src + "x = tbl;", "x")
assert list(tbl[:, 0]) == [58, 44, 54]
assert abs(tbl[0, 1] - 100 * 58 / 156) < 1e-9
assert list(tbl[:, 2]) == [1, 3, 2]
assert num(src + "x = info.topTechnical;") == 1
# Planning matrix: adj weights proportional to
# [5*(5/3)*1.5, 3*1*1, 4*(4/3)*1] = [12.5, 3, 5.333] -> norm
# [0.6, 0.144, 0.256].
srcp = ("[tbl, info] = qfd([5 3 4], [9 1 3; 3 9 1; 1 3 9], "
        "'Current', [3 3 3], 'Planned', [5 3 4], "
        "'SalesPoint', [1.5 1 1]); ")
aw = val(srcp + "x = info.adjustedWeights;", "x")
assert all(abs(aw[0, j] - [0.6, 0.144, 0.256][j]) < 1e-9
           for j in range(3))
# Roof conflict between technical 1 and 2 (-0.9) is reported with
# combined importance 37.18+28.21=65.38; synergy 1-3 (+0.8).
srcr = ("[tbl, info] = qfd([5 3 4], [9 1 3; 3 9 1; 1 3 9], "
        "'Roof', [0 -0.9 0.8; -0.9 0 0; 0.8 0 0]); ")
assert num(srcr + "x = info.conflictCount;") == 1
conf = val(srcr + "x = info.conflicts;", "x")
assert list(conf[0, :2]) == [1, 2]
assert abs(conf[0, 3] - 100 * 102 / 156) < 1e-9
syn = val(srcr + "x = info.synergies;", "x")
assert list(syn[0, :2]) == [1, 3]
# Difficulty divides priority.
srcd = "[tbl, info] = qfd([5 3 4], [9 1 3; 3 9 1; 1 3 9], 'Difficulty', [2 1 1]); "
assert abs(num(srcd + "x = tbl(1,6);")
           - num(srcd + "x = tbl(1,2);") / 2) < 1e-9
expect_error("[t, i] = qfd([5 3], [9 5; 3 9]);")
expect_error("[t, i] = qfd([5 3 4], [9 1; 3 9]);")
expect_error("[t, i] = qfd([5 3], [9 1; 3 9], 'Roof', [0 0.5; 0.1 0]);")
print("phase 530 qfd: all tests passed")
