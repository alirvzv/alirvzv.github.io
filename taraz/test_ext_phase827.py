#!/usr/bin/env python3
"""Phase 827 tests: accessibility Hansen/logsum. Hand-computed."""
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

# O=[100 100], beta=1, C=[0 log2] -> acc=100+100/2=150,
# logsum=log(150).
e = env("[acc,info]=accessibility([100 100],[0 log(2)],1);")
assert abs(e["acc"][0, 0] - 150.0) < 1e-9
info = e["info"].data[0][0]
assert abs(info["logsum"][0, 0] - math.log(150)) < 1e-9
assert math.isnan(info["cumulative"][0, 0])
assert info["totalOpportunities"][0, 0] == 200

# Two origins, cumulative threshold 15:
# acc1=100+200*exp(-1)+50*exp(-2); acc2=100*exp(-1)+200+50*exp(-1)
# cumulative1=100+200=300 (costs 0,10 within 15; 20 outside),
# cumulative2=350.
e = env("[acc,info]=accessibility([100 200 50],"
        "[0 10 20;10 0 10],0.1,15);")
exp1 = 100 + 200 * math.exp(-1) + 50 * math.exp(-2)
exp2 = 150 * math.exp(-1) + 200
assert np.allclose(e["acc"], [[exp1, exp2]])
info = e["info"].data[0][0]
assert np.allclose(info["cumulative"], [[300, 350]])
assert info["bestOrigin"][0, 0] == 2

# Larger beta decays faster: accessibility falls.
e1 = env("[acc,info]=accessibility([100 100],[0 10],0.1);")
e2 = env("[acc,info]=accessibility([100 100],[0 10],0.5);")
assert e2["acc"][0, 0] < e1["acc"][0, 0]
assert abs(e1["acc"][0, 0] - (100 + 100 * math.exp(-1))) < 1e-9

expect_error("accessibility([100 100],[0 10],0);")      # beta
expect_error("accessibility([100],[0 10],0.1);")        # C cols
expect_error("accessibility([-5 100],[0 10],0.1);")     # opp<0
expect_error("accessibility([100 100],[0 -10],0.1);")   # cost<0
print("phase827 ok")
