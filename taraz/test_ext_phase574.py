#!/usr/bin/env python3
"""Phase 574 tests: timetable2. Hand-computed grids and merges."""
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


# Duplicate day2 values 20,40 merge to mean 30; linear grid days 0..4:
# 0, 15, 30, 55, 80.
src = ("t = datetime(2026,1,1) + days([0;2;2;4]); "
       "[TT, info] = timetable2(t, [0;20;40;80], 'TimeStep', 1, "
       "'VariableNames', {'v'}); ")
assert list(val(src + "x = TT.v;", "x").ravel()) == [0, 15, 30, 55, 80]
assert num(src + "x = info.duplicatesMerged;") == 1
assert num(src + "x = info.rowsOut;") == 5
assert num(src + "x = istimetable(TT);") == 1
assert num(src + "x = info.maxGapDays;") == 2
assert num(src + "x = info.missingSteps;") == 2

# Unsorted input sorts; previous/next/nearest on grid 0,1,2 from
# samples (0,0),(2,20): previous [0,0,20], next [0,20,20],
# nearest [0,0,20] (tie at day1 takes earlier).
for method, want in (("previous", [0, 0, 20]), ("next", [0, 20, 20]),
                     ("nearest", [0, 0, 20])):
    src = (f"t = datetime(2026,1,1) + days([2;0]); "
           f"TT = timetable2(t, [20;0], 'TimeStep', 1, 'Method', "
           f"'{method}', 'VariableNames', {{'v'}}); ")
    assert list(val(src + "x = TT.v;", "x").ravel()) == want, method

# fillmissing keeps only exact timestamps.
src = ("t = datetime(2026,1,1) + days([0;2]); "
       "TT = timetable2(t, [0;20], 'TimeStep', 1, 'Method', "
       "'fillmissing', 'VariableNames', {'v'}); ")
v = val(src + "x = TT.v;", "x").ravel()
assert v[0] == 0 and math.isnan(v[1]) and v[2] == 20

# Bin aggregation: days 0,1,2,3 values 1,2,3,4, step 2 mean bins
# [0,2):(1+2)/2=1.5, [2,4]:(3+4)/2=3.5 (last bin takes endpoint day3;
# grid is 0,2 plus appended 4? span 3 -> grid 0,2 then append 4,
# bins [0,2),[2,4),[4,6] -> 1.5, 3.5, NaN).
src = ("t = datetime(2026,1,1) + days([0;1;2;3]); "
       "TT = timetable2(t, [1;2;3;4], 'TimeStep', 2, 'Method', 'mean', "
       "'VariableNames', {'v'}); ")
v = val(src + "x = TT.v;", "x").ravel()
assert v[0] == 1.5 and v[1] == 3.5 and math.isnan(v[2])
src = ("t = datetime(2026,1,1) + days([0;1;2;3]); "
       "TT = timetable2(t, [1;2;3;4], 'TimeStep', 2, 'Method', 'sum', "
       "'VariableNames', {'v'}); ")
assert list(val(src + "x = TT.v;", "x").ravel()[:2]) == [3, 7]

# Existing timetable input, duplicate last wins.
src = ("TT0 = timetable(datetime(2026,1,1) + days([0;1;1]), "
       "[1;2;9], 'VariableNames', {'v'}); "
       "[TT, info] = timetable2(TT0, 'DuplicateMethod', 'last'); ")
assert list(val(src + "x = TT.v;", "x").ravel()) == [1, 9]
assert bool(val(src + "x = info.isRegular;", "x")[0, 0]) is True

# Numeric times give a plain table with Time column.
src = "[T, info] = timetable2([0;2], [0;20], 'TimeStep', 1); "
assert list(val(src + "x = T.Time;", "x").ravel()) == [0, 1, 2]
assert list(val(src + "x = T.Var1;", "x").ravel()) == [0, 10, 20]

expect_error("TT = timetable2(datetime(2026,1,1), [1], 'Method', 'mean');")
expect_error("t = datetime(2026,1,1) + days([0;1]); TT = timetable2(t, [1]);")
expect_error("TT = timetable2([0;1], [1;2], 'TimeStep', -1);")
print("phase 574 timetable2: all tests passed")
