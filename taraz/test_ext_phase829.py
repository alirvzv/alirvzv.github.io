#!/usr/bin/env python3
"""Phase 829 tests: runwaycap. Hand-computed separations."""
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

# Single class: sep 5600 m at 70 m/s = 80 s > rot 50 -> cap 45/h.
e = env("[cap,info]=runwaycap(1,70,5600,50);")
assert abs(e["cap"][0, 0] - 45.0) < 1e-9
assert abs(e["info"].data[0][0]["meanSeparation"][0, 0] - 80) < 1e-9

# Runway occupancy dominates: rot 90 > 80 -> cap 40/h.
e = env("[cap,info]=runwaycap(1,70,5600,90);")
assert abs(e["cap"][0, 0] - 40.0) < 1e-9

# Two classes, p=[.5 .5], v=[100 50], sep all 5000, rot 0:
# time sep = [[50,100],[50,100]] (follower speed rules),
# mean = 75, capacity = 48.
e = env("[cap,info]=runwaycap([0.5 0.5],[100 50],"
        "[5000 5000;5000 5000],[0 0]);")
assert np.allclose(e["info"].data[0][0]["timeSeparation"],
                   [[50, 100], [50, 100]])
assert abs(e["cap"][0, 0] - 48.0) < 1e-9

# Delay, single class cap 45, demand 22.5 -> rho=0.5,
# service deterministic 80 s: E[S^2]=6400, lam=22.5/3600,
# Wq = lam*6400/(2*0.5) = 40 s.
e = env("[cap,info]=runwaycap(1,70,5600,50,22.5);")
info = e["info"].data[0][0]
assert abs(info["utilization"][0, 0] - 0.5) < 1e-12
assert abs(info["meanDelay"][0, 0] - 40.0) < 1e-9

# Demand at capacity: infinite delay.
e = env("[cap,info]=runwaycap(1,70,5600,50,45);")
assert np.isinf(e["info"].data[0][0]["meanDelay"][0, 0])

expect_error("runwaycap([0.5 0.4],[70 55],[1 1;1 1],[1 1]);")  # sum p
expect_error("runwaycap([0.5 0.5],[70],[1 1;1 1],[1 1]);")    # sizes
expect_error("runwaycap(1,0,5600,50);")                       # v=0
print("phase829 ok")
