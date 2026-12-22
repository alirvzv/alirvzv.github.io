#!/usr/bin/env python3
"""Phase 823 tests: tdshortest FIFO earliest arrival.
Hand-computed route switch by departure time."""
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

# Route 1-2-4: edge 1-2 degrades 10 -> 30 over [0,60], 2-4 is 10.
# Route 1-3-4: 25+25=50 always.
# Depart 0: via 2: edge 1-2 takes 10, arrive node 2 at t=10,
# edge 2-4 then takes 10+20*(10/60)=13.333, arrival 23.333
# (best, versus 50 via node 3).
# Depart 60: via 2 arrives 60+30+10=100; via 3 arrives 110.
#   -> still via 2. Make 2-4 also degrade to force a switch:
E = "[1 2;2 4;1 3;3 4]"
TT = "[10 30;10 30;25 25;25 25]"
e = env(f"[path,arr,info]=tdshortest({E},[0 60],{TT},1,4,0);")
assert e["path"].ravel().tolist() == [1, 2, 4]
assert abs(e["arr"][0, 0] - (10 + 10 + 20 * 10 / 60)) < 1e-9
# Depart 60: via 2 = 60+30+30=120, via 3 = 60+50=110 -> via 3.
e = env(f"[path,arr,info]=tdshortest({E},[0 60],{TT},1,4,60);")
assert e["path"].ravel().tolist() == [1, 3, 4]
assert abs(e["arr"][0, 0] - 110.0) < 1e-9
info = e["info"].data[0][0]
assert abs(info["travelTime"][0, 0] - 50.0) < 1e-9
assert np.allclose(info["legs"],
                   [[1, 3, 60, 85, 25], [3, 4, 85, 110, 25]])

# Interpolation: depart 30, edge 1-2 travel = 20, arrive node2
# at 50, edge 2-4 travel at 50 = 10+20*(50/60)=26.6667,
# arrival 76.6667 < via 3 (80). 
e = env(f"[path,arr]=tdshortest({E},[0 60],{TT},1,4,30);")
assert e["path"].ravel().tolist() == [1, 2, 4]
assert abs(e["arr"][0, 0] - (50 + 10 + 20 * 50 / 60)) < 1e-9

# Source == target: zero travel.
e = env(f"[path,arr]=tdshortest({E},[0 60],{TT},1,1,5);")
assert e["path"].ravel().tolist() == [1]
assert e["arr"][0, 0] == 5

# FIFO violation: travel drops 100 -> 0 over [0,60], arrival
# 100 -> 60 decreasing.
expect_error("tdshortest([1 2],[0 60],[100 0],1,2,0);")
# Unreachable target.
expect_error("tdshortest([1 2;3 4],[0 60],[5 5;5 5],1,4,0);")
# TT shape mismatch.
expect_error(f"tdshortest({E},[0 60],[10 30],1,4,0);")
print("phase823 ok")
