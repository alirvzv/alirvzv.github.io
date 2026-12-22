#!/usr/bin/env python3
"""Phase 526 tests: acceptsampling. Hand-computed / reference values."""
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

# Classic design p1=0.01 alpha=0.05 p2=0.08 beta=0.10:
# minimal plan n=65, c=2 (Pa(.01)=0.9724, Pa(.08)=0.0991);
# n=63,c=2 fails consumer (0.1111), c=1 needs n with Pa(.01)<0.95.
src = "[plan, info] = acceptsampling(0.01, 0.05, 0.08, 0.10); "
plan = val(src + "x = plan;", "x")
assert list(plan[0]) == [65, 2]
assert abs(num(src + "x = info.PaAtP1;") - 0.97241) < 1e-4
assert abs(num(src + "x = info.PaAtP2;") - 0.09910) < 1e-4
# Poisson plan is slightly larger: n=67, c=2.
srcp = "[plan, info] = acceptsampling(0.01, 0.05, 0.08, 0.10, 'Type', 'poisson'); "
assert list(val(srcp + "x = plan;", "x")[0]) == [67, 2]
# Finite lot N=200 shrinks the plan (hypergeometric): n=44, c=1,
# and both risk points still hold.
srcl = "[plan, info] = acceptsampling(0.01, 0.05, 0.08, 0.10, 'LotSize', 200); "
assert list(val(srcl + "x = plan;", "x")[0]) == [44, 1]
assert num(srcl + "x = info.PaAtP1;") >= 0.95
assert num(srcl + "x = info.PaAtP2;") <= 0.10
# Eval mode matches the binomial CDF: Pa for n=65,c=2,p=0.01.
assert abs(num("x = acceptsampling('eval', 65, 2, 0.01);")
           - 0.97241) < 1e-4
assert abs(num("x = acceptsampling('eval', 10, 0, 0.1);")
           - 0.9 ** 10) < 1e-12
expect_error("[p, i] = acceptsampling(0.08, 0.05, 0.01, 0.10);")
expect_error("[p, i] = acceptsampling(0.01, 0.6, 0.08, 0.10);")
expect_error("x = acceptsampling('eval', 10, 10, 0.1);")
print("phase 526 acceptsampling: all tests passed")
