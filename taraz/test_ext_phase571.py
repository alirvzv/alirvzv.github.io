#!/usr/bin/env python3
"""Phase 571 tests: tablejoin. Hand-computed joins."""
import math

import numpy as np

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


PRE = ("T1 = table([1;2;2;4], [10;20;21;40], 'VariableNames', "
       "{'id','v'}); "
       "T2 = table([2;2;3], [200;201;300], 'VariableNames', "
       "{'id','w'}); ")

# inner: id=2 twice x twice = 4 rows, v/w cartesian in order.
src = PRE + "[T, info] = tablejoin(T1, T2); "
assert num(src + "x = height(T);") == 4
assert list(val(src + "x = T.v;", "x").ravel()) == [20, 20, 21, 21]
assert list(val(src + "x = T.w;", "x").ravel()) == [200, 201, 200, 201]
assert num(src + "x = info.matchedLeft;") == 2
assert num(src + "x = info.unmatchedRight;") == 1

# left: 1 and 4 keep rows with NaN w -> 6 rows.
src = PRE + "[T, info] = tablejoin(T1, T2, 'Type', 'left'); "
assert num(src + "x = height(T);") == 6
w = val(src + "x = T.w;", "x").ravel()
assert math.isnan(w[0]) and math.isnan(w[5]) and w[1] == 200

# full: left 6 + unmatched right id=3 -> 7 rows, v NaN there.
src = PRE + "[T, info] = tablejoin(T1, T2, 'Type', 'full'); "
assert num(src + "x = height(T);") == 7
assert list(val(src + "x = T.id;", "x").ravel()) == [1, 2, 2, 2, 2, 4, 3]
assert math.isnan(val(src + "x = T.v;", "x").ravel()[6])

# right: 4 matched + id=3 -> 5 rows.
src = PRE + "T = tablejoin(T1, T2, 'Type', 'right'); "
assert num(src + "x = height(T);") == 5

# semi: left rows with a match, once each (both id=2 rows); anti: 1,4.
src = PRE + "T = tablejoin(T1, T2, 'Type', 'semi'); "
assert list(val(src + "x = T.v;", "x").ravel()) == [20, 21]
src = PRE + "T = tablejoin(T1, T2, 'Type', 'anti'); "
assert list(val(src + "x = T.id;", "x").ravel()) == [1, 4]

# cross: 4x3 = 12.
src = PRE + "[T, info] = tablejoin(T1, T2, 'Type', 'cross'); "
assert num(src + "x = info.outputRows;") == 12

# Differently-named keys + text keys; NaN key never matches.
src = ("A = table({'a';'b'}, [1;2], 'VariableNames', {'k','v'}); "
       "B = table({'b';'c'}, [20;30], 'VariableNames', {'key','w'}); "
       "[T, info] = tablejoin(A, B, 'Type', 'full', 'LeftKeys', 'k', "
       "'RightKeys', 'key'); ")
assert num(src + "x = height(T);") == 3
assert num(src + "x = info.matchedLeft;") == 1
src = ("A = table([1;NaN], [1;2], 'VariableNames', {'id','v'}); "
       "B = table([NaN;1], [20;10], 'VariableNames', {'id','w'}); "
       "T = tablejoin(A, B); ")
assert num(src + "x = height(T);") == 1
assert num(src + "x = T.w;") == 10

# Non-key clash gets _T1/_T2.
src = ("A = table([1;2], [1;2], 'VariableNames', {'id','v'}); "
       "B = table([2;3], [9;8], 'VariableNames', {'id','v'}); "
       "T = tablejoin(A, B, 'Keys', 'id'); x = T.v_T1; y = T.v_T2;")
assert num(src) == 2 and num(src, "y") == 9

expect_error(PRE + "T = tablejoin(T1, T2, 'Type', 'sideways');")
expect_error("T = tablejoin([1 2], [3 4]);")
expect_error(PRE + "T = tablejoin(T1, T2, 'Keys', 'nope');")
expect_error(PRE + "T = tablejoin(T1, T2, 'LeftKeys', 'id');")
print("phase 571 tablejoin: all tests passed")
