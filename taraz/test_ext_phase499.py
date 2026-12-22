#!/usr/bin/env python3
"""Phase 499 tests: returns. Hand-solved disposition LP."""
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

# Help example by hand: grade 1 (600 units) values 50/20/0, grade 2
# (400) values 10/15/0; capacities 400/500/1000.  Option 1 takes 400
# of grade 1 (50 each); option 2 takes the other 200 of grade 1 and
# 300 of grade 2; 100 of grade 2 are scrapped.
# Value = 400*50 + 200*20 + 300*15 = 28500.
src = ("[alloc, value, info] = returns(1000, [0.6 0.4], "
       "[50 20 0; 10 15 0], [400 500 1000]); ")
assert abs(num(src + "x = value;") - 28500) < 1e-9
alloc = val(src + "x = alloc;", "x")
assert abs(alloc[0, 0] - 400) < 1e-9
assert abs(alloc[0, 1] - 200) < 1e-9
assert abs(alloc[1, 1] - 300) < 1e-9
assert abs(alloc[1, 2] - 100) < 1e-9
assert abs(alloc.sum() - 1000) < 1e-9
assert abs(num(src + "x = info.avgValuePerUnit;") - 28.5) < 1e-12
util = val(src + "x = info.utilisation;", "x").ravel()
assert abs(util[0] - 1) < 1e-12 and abs(util[1] - 1) < 1e-12
# Negative-value option is used only when forced: scrap at -5 with
# enough refurbish capacity takes nothing.
src = "[alloc, value, info] = returns(100, [1], [30 -5], [100 100]); "
alloc = val(src + "x = alloc;", "x")
assert abs(alloc[0, 0] - 100) < 1e-9 and abs(alloc[0, 1]) < 1e-9
assert abs(num(src + "x = value;") - 3000) < 1e-9
# Capacity below volume is an error, never a silent shortfall.
expect_error("[alloc] = returns(1000, [0.6 0.4], [50 20; 10 15], [400 500]);")
expect_error("[alloc] = returns(1000, [0.6 0.3], [50 20; 10 15], [400 900]);")
expect_error("[alloc] = returns(-5, [1], [30], [100]);")
print("phase 499 returns: all tests passed")
