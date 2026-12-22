#!/usr/bin/env python3
"""Phase 818 tests: logitroute MNL. Hand-computed."""
import math
import numpy as np
from mr import run_source, EvalError

def env(src):
    return run_source(src).env

def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Equal costs -> equal shares for any theta.
e = env("[p,info]=logitroute([10 10 10],0.7);")
assert np.allclose(e["p"], [[1/3, 1/3, 1/3]])
info = e["info"].data[0][0]
assert abs(info["entropy"][0, 0] - math.log(3)) < 1e-12
assert abs(info["expectedCost"][0, 0] - 10.0) < 1e-12

# theta=1, costs [0 log(2)]: weights 1 and 1/2 -> p=[2/3 1/3],
# logsum=log(1.5), perceived cost=-log(1.5).
e = env("[p,info]=logitroute([0 log(2)],1);")
assert np.allclose(e["p"], [[2/3, 1/3]])
info = e["info"].data[0][0]
assert abs(info["logsum"][0, 0] - math.log(1.5)) < 1e-12
assert abs(info["perceivedCost"][0, 0] + math.log(1.5)) < 1e-12
assert abs(info["expectedCost"][0, 0] - math.log(2)/3) < 1e-12
assert info["bestRoute"][0, 0] == 1

# ASC offsets cost: costs [10 10], asc [0 log(3)] -> p=[1/4 3/4].
e = env("[p,info]=logitroute([10 10],1,[0 log(3)]);")
assert np.allclose(e["p"], [[0.25, 0.75]])
assert e["info"].data[0][0]["bestRoute"][0, 0] == 2

# Large theta concentrates on the cheapest route; shares sum to 1.
e = env("[p,info]=logitroute([10 12 15],50);")
assert abs(float(np.sum(e["p"])) - 1.0) < 1e-12
assert e["p"][0, 0] > 0.999999

expect_error("logitroute([10 12],0);")        # theta not positive
expect_error("logitroute([10 12],-1);")
expect_error("logitroute([10 12],1,[0]);")    # asc size
expect_error("logitroute([],1);")             # empty costs
print("phase818 ok")
