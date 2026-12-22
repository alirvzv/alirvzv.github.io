#!/usr/bin/env python3
"""Phase 575 tests: synchronize. Hand-computed alignment."""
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


PRE = ("TT1 = timetable(datetime(2026,1,1) + days([0;2]), [0;20], "
       "'VariableNames', {'a'}); "
       "TT2 = timetable(datetime(2026,1,1) + days([1;3]), [100;300], "
       "'VariableNames', {'b'}); ")

# Union grid days 0..3, linear: a=[0,10,20,NaN], b=[NaN,100,200,300].
src = PRE + "[TT, info] = synchronize(TT1, TT2); "
a = val(src + "x = TT.a;", "x").ravel()
b = val(src + "x = TT.b;", "x").ravel()
assert list(a[:3]) == [0, 10, 20] and math.isnan(a[3])
assert math.isnan(b[0]) and list(b[1:]) == [100, 200, 300]
assert num(src + "x = info.rows;") == 4
assert num(src + "x = istimetable(TT);") == 1

# previous: a=[0,0,20,NaN] (day3 outside span), b=[NaN,100,100,300].
src = PRE + "TT = synchronize(TT1, TT2, 'Method', 'previous'); "
a = val(src + "x = TT.a;", "x").ravel()
b = val(src + "x = TT.b;", "x").ravel()
assert list(a[:3]) == [0, 0, 20] and math.isnan(a[3])
assert math.isnan(b[0]) and list(b[1:]) == [100, 100, 300]

# fillwithmissing: only own timestamps carry values.
src = PRE + "TT = synchronize(TT1, TT2, 'Method', 'fillwithmissing'); "
a = val(src + "x = TT.a;", "x").ravel()
assert a[0] == 0 and math.isnan(a[1]) and a[2] == 20

# Intersection of days {0,2} and {1,2,3} is {2}.
src = ("TT1 = timetable(datetime(2026,1,1) + days([0;2]), [0;20], "
       "'VariableNames', {'a'}); "
       "TT2 = timetable(datetime(2026,1,1) + days([1;2;3]), "
       "[100;200;300], 'VariableNames', {'b'}); "
       "[TT, info] = synchronize(TT1, TT2, 'Grid', 'intersection'); ")
assert num(src + "x = info.rows;") == 1
assert num(src + "x = TT.a;") == 20 and num(src + "x = TT.b;") == 200

# Regular grid over overlap [1,2] step 0.5: days 1,1.5,2;
# a linear 10,15,20; b (1,100)-(3,300): 100,150,200.
src = PRE + "[TT, info] = synchronize(TT1, TT2, 'TimeStep', 0.5); "
assert list(val(src + "x = TT.a;", "x").ravel()) == [10, 15, 20]
assert list(val(src + "x = TT.b;", "x").ravel()) == [100, 150, 200]

# (times, X) pairs and clashing names.
src = ("[TT, info] = synchronize([0;2], [0;20], [1;3], [100;300]); ")
assert list(val(src + "x = TT.Var1_1;", "x").ravel()[:3]) == [0, 10, 20]
b = val(src + "x = TT.Var1_2;", "x").ravel()
assert math.isnan(b[0]) and list(b[1:]) == [100, 200, 300]
assert list(val(src + "x = TT.Time;", "x").ravel()) == [0, 1, 2, 3]

expect_error(PRE + "TT = synchronize(TT1, TT2, 'Grid', 'regular');")
expect_error(PRE + "TT = synchronize(TT1, TT2, 'Method', 'cubic');")
expect_error("TT = synchronize([0;1], [1;2], [5;6], [1;2], "
             "'TimeStep', 1);")
print("phase 575 synchronize: all tests passed")
