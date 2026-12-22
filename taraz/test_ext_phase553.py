#!/usr/bin/env python3
"""Phase 553 tests: facilitylayout. Hand-computed expected values."""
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

# Pair weights F(i,j)+F(j,i): w12=20, w13=2, w23=20.  Start
# [1 3 2]: 20*2 + 2*1 + 20*1 = 62.  Best [1 2 3]:
# 20*1 + 2*2 + 20*1 = 44, one swap, improvement 18/62 = 29.03%.
src = ("F = [0 10 1; 10 0 10; 1 10 0]; D = [0 1 2; 1 0 1; 2 1 0]; "
       "[assign, info] = facilitylayout(F, D, [1 3 2]); ")
a = val(src + "x = assign;", "x")
assert [float(v) for v in a[0]] == [1, 2, 3]
assert num(src + "x = info.initialCost;") == 62
assert num(src + "x = info.finalCost;") == 44
assert num(src + "x = info.swaps;") == 1
assert abs(num(src + "x = info.improvementPct;") - 1800/62) < 1e-9
# Fixed department 2 at location 3 blocks the improving swap.
src2 = ("F = [0 10 1; 10 0 10; 1 10 0]; D = [0 1 2; 1 0 1; 2 1 0]; "
        "[a, i] = facilitylayout(F, D, [1 3 2], [0 1 0]); ")
assert num(src2 + "x = i.finalCost;") >= 44
a2 = val(src2 + "x = a;", "x")
assert float(a2[0, 1]) == 3
expect_error("[a, i] = facilitylayout([0 1; 1 0], [0 1; 1 0], [1 1]);")
print("phase 553 facilitylayout: all tests passed")
