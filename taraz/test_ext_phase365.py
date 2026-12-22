#!/usr/bin/env python3
"""Phase 365 tests: hand-counted groups, bins and pivot cells."""
import math

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src):
    return float(val(src)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

src = "[c,g] = groupcounts([3 1 2 2 3 3]); "
assert list(val(src + "x=c;").ravel()) == [1, 2, 3]
assert list(val(src + "x=g;").ravel()) == [1, 2, 3]
src = "[c,g] = groupcounts({'b','a','b','b','a'}); "
assert list(val(src + "x=c;").ravel()) == [2, 3]
assert val(src + "x=g;").data == [["a"], ["b"]]
# NaN is its own last group
src = "[c,g] = groupcounts([1 NaN 1 NaN]); "
assert list(val(src + "x=c;").ravel()) == [2, 2]
assert math.isnan(val(src + "x=g;")[1, 0])
# histcounts2: points (0.5,0.5),(1.5,0.5),(1.5,1.5),(2,2 right edge),(9,9 out)
src = ("N = histcounts2([0.5 1.5 1.5 2 9],[0.5 0.5 1.5 2 9],"
       "[0 1 2],[0 1 2]); x = N;")
assert val(src).tolist() == [[1, 0], [1, 2]]
# pivot mean: a/x:(1,3)->2 a/y:2 b/x:10 b/y: empty
src = ("[M,r,c] = pivot({'a','a','a','b'},{'x','y','x','x'},"
       "[1 2 3 10]); ")
assert num(src + "x=M(1,1);") == 2
assert num(src + "x=M(1,2);") == 2
assert num(src + "x=M(2,1);") == 10
assert math.isnan(num(src + "x=M(2,2);"))
assert val(src + "x=r;").data == [["a"], ["b"]]
src2 = ("[M,r,c] = pivot({'a','a','a','b'},{'x','y','x','x'},"
        "[1 2 3 10],'count'); ")
assert num(src2 + "x=M(1,1);") == 2 and num(src2 + "x=M(2,2);") == 0
src3 = "[M,r,c] = pivot([1 1 2],[1 1 1],[5 7 9],'sum'); "
assert num(src3 + "x=M(1,1);") == 12 and num(src3 + "x=M(2,1);") == 9
expect_error("N = histcounts2([1],[1 2],[0 1],[0 1]);")
expect_error("N = histcounts2([1],[1],[1 0],[0 1]);")
expect_error("[M,r,c] = pivot({'a'},{'x'},[1 2]);")
expect_error("[M,r,c] = pivot({'a'},{'x'},[1],'median');")
print("phase 365 groupcounts/histcounts2/pivot: all tests passed")
