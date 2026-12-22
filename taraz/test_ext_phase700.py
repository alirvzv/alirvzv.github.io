#!/usr/bin/env python3
"""Phase 700 tests: matrixfactor. Exact rank-1 recovery."""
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

# Rank-1 outer product [2;1;3]*[1 2 3] with (2,3)=3 hidden as 0.
src = ("R = [2 4 6; 1 2 0; 3 6 9]; [P, Q, info] = "
       "matrixfactor(R, 1, 'Lambda', 0.001, 'Iterations', 100, "
       "'Seed', 1); ")
assert abs(num(src + "x = info.pred(2,3);") - 3) < 0.15
assert num(src + "x = info.rmse;") < 0.05
curve = val(src + "x = info.rmseCurve;", "x").ravel()
assert curve[-1] <= curve[0]
assert val(src + "x = P;", "x").shape == (3, 1)
assert val(src + "x = Q;", "x").shape == (3, 1)
# Full-rank fit of a complete matrix drives RMSE near zero.
src2 = ("R = [5 3 4; 4 2 5; 1 5 3]; [P, Q, info] = "
        "matrixfactor(R, 3, 'Lambda', 0.0001, 'Iterations', 60, "
        "'Seed', 1); ")
assert num(src2 + "x = info.rmse;") < 0.05
expect_error("matrixfactor([1 2; 3 4], 3);")
expect_error("matrixfactor(zeros(3,3), 1);")
expect_error("matrixfactor([1 2; 3 4], 1, 'Lambda', -1);")
print("phase 700 matrixfactor: all tests passed")
