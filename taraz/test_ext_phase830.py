#!/usr/bin/env python3
"""Phase 830 tests: berthcap Erlang-C. Hand-computed."""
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

# M/M/1: lam=2, mu=4 -> rho=0.5, Pw=rho=0.5,
# Wq=0.5/(4-2)=0.25, Lq=0.5, turnaround=0.25+0.25=0.5.
e = env("[cap,info]=berthcap(2,4,1);")
assert e["cap"][0, 0] == 4
info = e["info"].data[0][0]
assert abs(info["utilization"][0, 0] - 0.5) < 1e-12
assert abs(info["pWait"][0, 0] - 0.5) < 1e-12
assert abs(info["meanWaitQueue"][0, 0] - 0.25) < 1e-12
assert abs(info["meanQueue"][0, 0] - 0.5) < 1e-12
assert abs(info["meanTurnaround"][0, 0] - 0.5) < 1e-12

# M/M/2: lam=2, mu=2 -> a=1, rho=0.5. Erlang B(2,1)=0.2,
# Pw=0.2/(1-0.5*0.8)=0.2/0.6=1/3. Wq=(1/3)/(4-2)=1/6.
e = env("[cap,info]=berthcap(2,2,2);")
info = e["info"].data[0][0]
assert abs(info["pWait"][0, 0] - 1/3) < 1e-12
assert abs(info["meanWaitQueue"][0, 0] - 1/6) < 1e-12
assert abs(info["meanQueue"][0, 0] - 1/3) < 1e-12
assert abs(info["meanShips"][0, 0] - (1/3 + 1)) < 1e-12

# Allen-Cunneen: cv=0 halves the M/M/c wait; cv=1 unchanged.
e0 = env("[cap,info]=berthcap(2,2,2,0);")
e1 = env("[cap,info]=berthcap(2,2,2,1);")
assert abs(e0["info"].data[0][0]["meanWaitQueue"][0, 0]
           - 1/12) < 1e-12
assert abs(e1["info"].data[0][0]["meanWaitQueue"][0, 0]
           - 1/6) < 1e-12

# More berths at fixed load cut waiting sharply.
ea = env("[cap,info]=berthcap(3,1,4);")
eb = env("[cap,info]=berthcap(3,1,6);")
assert (eb["info"].data[0][0]["meanWaitQueue"][0, 0]
        < ea["info"].data[0][0]["meanWaitQueue"][0, 0])

expect_error("berthcap(4,1,4);")   # rho=1 unstable
expect_error("berthcap(5,1,4);")   # rho>1
expect_error("berthcap(0,1,4);")   # lambda
expect_error("berthcap(1,1,0);")   # c
print("phase830 ok")
