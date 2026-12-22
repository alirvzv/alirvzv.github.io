#!/usr/bin/env python3
"""Phase 820 tests: transitfreq Mohring rule. Hand-computed."""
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

# Q=1000,K=50,lf=0.8,c=100,w=20,T=1: Mohring sqrt(20000/200)=10,
# capacity floor 1000/40=25 binds. headway=2.4 min, fleet=25,
# operator=100*25=2500, waiting=20*1000/50=400.
e = env("[f,h,info]=transitfreq(1000,50,0.8,100,20,1);")
assert abs(e["f"][0, 0] - 25.0) < 1e-9
assert abs(e["h"][0, 0] - 2.4) < 1e-9
info = e["info"].data[0][0]
assert abs(info["mohringFreq"][0, 0] - 10.0) < 1e-9
assert abs(info["capacityFreq"][0, 0] - 25.0) < 1e-9
assert info["fleet"][0, 0] == 25
assert abs(info["operatorCost"][0, 0] - 2500) < 1e-9
assert abs(info["waitingCost"][0, 0] - 400) < 1e-9
assert info["binding"] == "capacity"
assert abs(info["loadFactorActual"][0, 0] - 0.8) < 1e-9

# Mohring binds: big vehicles K=200 -> floor 1000/160=6.25 < 10.
# At f=10 operator=1000 and waiting=1000 (balanced, Mohring).
e = env("[f,h,info]=transitfreq(1000,200,0.8,100,20,1);")
assert abs(e["f"][0, 0] - 10.0) < 1e-9
assert abs(e["h"][0, 0] - 6.0) < 1e-9
info = e["info"].data[0][0]
assert info["binding"] == "mohring"
assert abs(info["operatorCost"][0, 0]
           - info["waitingCost"][0, 0]) < 1e-9

# Policy headway cap 5 min -> f>=12 beats Mohring 10 (K=200).
e = env("[f,h,info]=transitfreq(1000,200,0.8,100,20,1,5);")
assert abs(e["f"][0, 0] - 12.0) < 1e-9
assert e["info"].data[0][0]["binding"] == "policy"

# Square-root scaling: quadrupling Q doubles Mohring frequency.
e = env("[f,h,info]=transitfreq(4000,1000,1,100,20,1);")
assert abs(e["info"].data[0][0]["mohringFreq"][0, 0] - 20.0) < 1e-9

expect_error("transitfreq(1000,50,1.2,100,20,1);")  # lf>1
expect_error("transitfreq(0,50,0.8,100,20,1);")     # Q=0
expect_error("transitfreq(1000,50,0.8,100,20,0);")  # T=0
print("phase820 ok")
