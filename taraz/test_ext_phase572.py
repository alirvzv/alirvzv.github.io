#!/usr/bin/env python3
"""Phase 572 tests: groupsummary2. Hand-computed statistics."""
import math

import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Groups 1:[10,20] mean 15 std sqrt(50); 2:[30,50] mean 40 std sqrt(200).
src = ("[T, info] = groupsummary2([1;1;2;2], [10;20;30;50], "
       "{'mean','std','count','median','range'}); ")
assert list(val(src + "x = T.Group;", "x").ravel()) == [1, 2]
assert list(val(src + "x = T.Count;", "x").ravel()) == [2, 2]
assert list(val(src + "x = T.V1_mean;", "x").ravel()) == [15, 40]
assert np.allclose(val(src + "x = T.V1_std;", "x").ravel(),
                   [math.sqrt(50), math.sqrt(200)])
assert list(val(src + "x = T.V1_median;", "x").ravel()) == [15, 40]
assert list(val(src + "x = T.V1_range;", "x").ravel()) == [10, 20]
assert float(val(src + "x = info.groupCount;", "x")[0, 0]) == 2

# Text groups, NaN omitted: a:[1,3] mean 2; b:[10] (NaN dropped).
src = ("T = groupsummary2({'b';'a';'a';'b'}, [10;1;3;NaN], "
       "{'mean','count','sum'}); ")
assert list(val(src + "x = T.V1_mean;", "x").ravel()) == [2, 10]
assert list(val(src + "x = T.V1_count;", "x").ravel()) == [2, 1]
assert list(val(src + "x = T.V1_sum;", "x").ravel()) == [4, 10]
grp = val(src + "x = T.Group;", "x")
assert [r[0] for r in grp.data] == ["a", "b"]

# Quartiles of 1..4: q1=1.75 q3=3.25 iqr=1.5 p90=3.7 (linear interp).
src = ("T = groupsummary2([1;1;1;1], [1;2;3;4], "
       "{'q1','q3','iqr','p90','sem'}); ")
assert abs(float(val(src + "x = T.V1_q1;", "x")[0, 0]) - 1.75) < 1e-12
assert abs(float(val(src + "x = T.V1_q3;", "x")[0, 0]) - 3.25) < 1e-12
assert abs(float(val(src + "x = T.V1_iqr;", "x")[0, 0]) - 1.5) < 1e-12
assert abs(float(val(src + "x = T.V1_p90;", "x")[0, 0]) - 3.7) < 1e-12
# sem = std/sqrt(4), std of 1..4 = sqrt(5/3)
assert abs(float(val(src + "x = T.V1_sem;", "x")[0, 0])
           - math.sqrt(5 / 3) / 2) < 1e-12

# Multi-key numeric groups and two value columns with names.
src = ("T = groupsummary2([1 1; 1 2; 1 1], [10 100; 20 200; 30 300], "
       "'mean', 'ValueNames', {'a','b'}); ")
assert list(val(src + "x = T.Group1;", "x").ravel()) == [1, 1]
assert list(val(src + "x = T.Group2;", "x").ravel()) == [1, 2]
assert list(val(src + "x = T.a_mean;", "x").ravel()) == [20, 20]
assert list(val(src + "x = T.b_mean;", "x").ravel()) == [200, 200]

# Missing label dropped by default, kept last with IncludeMissing.
src = ("[T, info] = groupsummary2([1;NaN;1], [10;99;30], 'mean'); ")
assert float(val(src + "x = info.droppedMissing;", "x")[0, 0]) == 1
assert float(val(src + "x = height(T);", "x")[0, 0]) == 1
src = ("T = groupsummary2([1;NaN;1], [10;99;30], 'mean', "
       "'IncludeMissing', true); ")
assert list(val(src + "x = T.V1_mean;", "x").ravel()) == [20, 99]

# Skew of [0,0,0,10]: mean 2.5, m2=18.75, m3=93.75 -> 93.75/18.75^1.5
src = "T = groupsummary2([1;1;1;1], [0;0;0;10], 'skew'); "
assert abs(float(val(src + "x = T.V1_skew;", "x")[0, 0])
           - 93.75 / 18.75 ** 1.5) < 1e-12

expect_error("T = groupsummary2([1;2], [10;20;30], 'mean');")
expect_error("T = groupsummary2([1;2], [10;20], {'bogus'});")
expect_error("T = groupsummary2([1;2], [10;20], 'mean', 'Nope', 1);")
print("phase 572 groupsummary2: all tests passed")
