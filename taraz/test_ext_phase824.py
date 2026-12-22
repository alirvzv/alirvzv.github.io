#!/usr/bin/env python3
"""Phase 824 tests: parkingqueue Erlang-B / M/M/c/K.
Hand-computed small cases."""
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

# Erlang B, offered load a=1: c=1 -> B=1/2; c=2 ->
# (1/2)/(1+1+1/2)=0.2.
e = env("[b,info]=parkingqueue(2,2,1);")
assert abs(e["b"][0, 0] - 0.5) < 1e-12
assert abs(e["info"].data[0][0]["offeredLoad"][0, 0] - 1) < 1e-12
e = env("[b,info]=parkingqueue(2,2,2);")
assert abs(e["b"][0, 0] - 0.2) < 1e-12
info = e["info"].data[0][0]
# probs proportional [1,1,1/2] -> [0.4,0.4,0.2];
# mean occupied 0.4+0.4=0.8, occupancy 0.4.
assert np.allclose(info["probs"], [[0.4, 0.4, 0.2]])
assert abs(info["meanOccupied"][0, 0] - 0.8) < 1e-12
assert abs(info["occupancy"][0, 0] - 0.4) < 1e-12
assert abs(info["admittedRate"][0, 0] - 1.6) < 1e-12

# M/M/1/2 (c=1,K=1), lam=mu=1: states 0,1,2 equiprobable.
# blocking=1/3, mean queue=P(2)=1/3, admitted=2/3,
# mean wait=(1/3)/(2/3)=0.5, mean stay=0.5+1=1.5.
e = env("[b,info]=parkingqueue(1,1,1,1);")
assert abs(e["b"][0, 0] - 1/3) < 1e-12
info = e["info"].data[0][0]
assert np.allclose(info["probs"], [[1/3, 1/3, 1/3]])
assert abs(info["meanQueue"][0, 0] - 1/3) < 1e-12
assert abs(info["meanWait"][0, 0] - 0.5) < 1e-12
assert abs(info["meanStay"][0, 0] - 1.5) < 1e-12

# More spaces at fixed load strictly reduce blocking; a waiting
# room also reduces it versus the loss system.
e1 = env("[b,info]=parkingqueue(20,0.5,50);")
e2 = env("[b,info]=parkingqueue(20,0.5,60);")
e3 = env("[b,info]=parkingqueue(20,0.5,50,10);")
assert e2["b"][0, 0] < e1["b"][0, 0]
assert e3["b"][0, 0] < e1["b"][0, 0]
assert abs(float(np.sum(e3["info"].data[0][0]["probs"])) - 1) < 1e-12

expect_error("parkingqueue(0,1,5);")     # lambda
expect_error("parkingqueue(1,0,5);")     # mu
expect_error("parkingqueue(1,1,0);")     # c
expect_error("parkingqueue(1,1,5,-1);")  # K
print("phase824 ok")
