#!/usr/bin/env python3
"""Phase 520 tests: msastudy. Hand-computed / reference values."""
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

# Hand ANOVA: part means 10.1/12.1, op means 11.0/11.2, cell means
# 10.05,10.15,12.05,12.15. SS_part=8, SS_op=0.02, SS_int=0,
# SS_err=0.02 (df4, MSE=0.005). EV=sqrt(.005)=0.07071,
# var_op=(0.02-0)/4=0.005, GRR=sqrt(0.01)=0.1, PV=sqrt(2)=1.41421.
src = ("[tbl, info] = msastudy([1 1 10.0; 1 1 10.1; 1 2 10.2; "
       "1 2 10.1; 2 1 12.0; 2 1 12.1; 2 2 12.2; 2 2 12.1], "
       "'Tolerance', 2); ")
assert abs(num(src + "x = tbl(1,1);") - 8) < 1e-9
assert abs(num(src + "x = tbl(2,1);") - 0.02) < 1e-9
assert abs(num(src + "x = tbl(3,1);") - 0) < 1e-9
assert abs(num(src + "x = tbl(4,1);") - 0.02) < 1e-9
assert abs(num(src + "x = info.EV;") - math.sqrt(0.005)) < 1e-9
assert abs(num(src + "x = info.GRR;") - 0.1) < 1e-9
assert abs(num(src + "x = info.PV;") - math.sqrt(2)) < 1e-9
# %study = 0.1/sqrt(2.01)*100 = 7.053; %tol = 6*0.1/2*100 = 30.
assert abs(num(src + "x = info.pctStudyGRR;")
           - 100 * 0.1 / math.sqrt(2.01)) < 1e-9
assert abs(num(src + "x = info.pctToleranceGRR;") - 30) < 1e-9
assert num(src + "x = info.ndc;") == 19  # trunc(1.41*1.41421/0.1)
assert val(src + "x = info.verdict;", "x") == "acceptable"
assert num(src + "x = info.nParts;") == 2
expect_error("[t, i] = msastudy([1 1 10; 1 2 10; 2 1 12; 2 2 12]);")
expect_error("[t, i] = msastudy([1 1 10; 1 1 10.1; 2 1 12; 2 1 12.1]);")
expect_error("[t, i] = msastudy([1 1 10; 1 1 10.1; 1 2 10.2; 2 1 12; 2 1 12.1; 2 2 12.2; 2 2 12.1]);")
print("phase 520 msastudy: all tests passed")
