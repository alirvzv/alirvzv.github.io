#!/usr/bin/env python3
"""Phase 704 tests: stereovision. Exact 3-pixel disparity."""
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

# R is L shifted so L(x) matches R(x-3): disparity is exactly 3 and
# depth = focal*baseline/disp = 500*0.1/3 = 16.666...
src = ("L = mod((1:20)'*7 + (1:30)*13, 17); "
       "R = [L(:,4:30), zeros(20,3)]; "
       "[disp, depth, info] = stereovision(L, R, 0.1, 500); ")
assert abs(num(src + "x = disp(10, 15);") - 3) < 0.01
assert abs(num(src + "x = depth(10, 15);") - 50.0 / 3.0) < 0.05
assert abs(num(src + "x = info.medianDisparity;") - 3) < 0.01
assert abs(num(src + "x = info.medianDepth;") - 50.0 / 3.0) < 0.05
assert num(src + "x = info.validFraction;") > 0.5
# Doubling the baseline doubles the depth at the same disparity.
src2 = ("L = mod((1:20)'*7 + (1:30)*13, 17); "
        "R = [L(:,4:30), zeros(20,3)]; "
        "[disp, depth] = stereovision(L, R, 0.2, 500); "
        "x = depth(10, 15);")
assert abs(num(src2) - 100.0 / 3.0) < 0.1
# Zero disparity (identical images): depth is infinite, not finite.
src3 = ("L = mod((1:20)'*7 + (1:30)*13, 17); "
        "[disp, depth] = stereovision(L, L, 0.1, 500); "
        "x = disp(10, 15);")
assert abs(num(src3)) < 0.01
expect_error("stereovision(ones(5,5), ones(5,6), 0.1, 500);")
expect_error("stereovision(ones(5,5), ones(5,5), -0.1, 500);")
expect_error("stereovision(ones(5,5), ones(5,5), 0.1, 0);")
print("phase 704 stereovision: all tests passed")
