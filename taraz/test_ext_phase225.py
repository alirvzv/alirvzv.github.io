#!/usr/bin/env python3
"""Phase 225 tests: echelon base stock. Hand-computed."""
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

# Single stage = newsvendor: mu=10, sigma=2, L=4 -> lead demand
# N(40, 4^2); h=1, p=9 -> critical fractile 9/10, z=1.2815516,
# S = 40 + 4*1.2815516 = 45.126206.
e = env("[S,cost,info]=echelon(10,2,4,1,9);")
assert abs(e["S"][0, 0] - 45.126206) < 1e-4, e["S"]
assert abs(e["info"].data[0][0]["z"][0, 0] - 1.2815516) < 1e-5
# Cost: h*E on-hand + p*E shortage with sd=4:
# phi(z)=0.175498, E[(S-D)+]=4*(phi+z*0.9)=5.31559,
# E[(D-S)+]=4*(phi-z*0.1)=0.18937 -> cost=5.31559+9*0.18937=7.0199.
assert abs(e["cost"][0, 0] - 7.0199) < 1e-3, e["cost"]

# Deterministic demand: no safety stock, S = mu*cumsum(L).
e = env("[S,cost,info]=echelon(10,0,[1 2 3],[1 0.5 0.2],9);")
assert np.allclose(e["S"], [[10, 30, 60]])
assert np.allclose(e["info"].data[0][0]["local"], [[10, 20, 30]])
assert e["cost"][0, 0] == 0.0

# Three stages: echelon levels increase upstream, local levels
# sum to the top echelon level, cost positive.
e = env("[S,cost,info]=echelon(10,2,[1 2 3],[1 0.5 0.2],9);")
S = e["S"].ravel()
assert np.all(np.diff(S) > 0), S
local = e["info"].data[0][0]["local"].ravel()
assert abs(local.sum() - S[-1]) < 1e-9
assert e["cost"][0, 0] > 0
assert 0 < e["info"].data[0][0]["fillRate"][0, 0] <= 1

expect_error("echelon(10,2,[1 2],[1],9);")      # L/h length mismatch
expect_error("echelon(10,-1,4,1,9);")           # negative sigma
expect_error("echelon(10,2,4,1,0);")            # p must be positive
expect_error("echelon(10,2,-4,1,9);")           # negative lead time
print("phase225 ok")
