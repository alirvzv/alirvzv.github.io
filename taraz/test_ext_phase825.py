#!/usr/bin/env python3
"""Phase 825 tests: congestionprice. Independent reference solve
with scipy brentq in the test, plus the no-congestion case."""
import numpy as np
from scipy.optimize import brentq
from mr import run_source, EvalError

def env(src):
    return run_source(src).env

def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# No congestion (alpha=0): toll exactly 0, q=A-B*vot*t0.
e = env("[toll,info]=congestionprice(4000,50,0.5,0,4,2000,20);")
assert abs(e["toll"][0, 0]) < 1e-12
info = e["info"].data[0][0]
assert abs(info["qFree"][0, 0] - (4000 - 50 * 20 * 0.5)) < 1e-6
assert abs(info["welfareGain"][0, 0]) < 1e-6

# Standard BPR case vs independent brentq reference.
A, B, t0, alpha, beta, C, vot = 4000, 50, 0.5, 0.15, 4, 2000, 20
def travel(q):
    return t0 * (1 + alpha * (q / C) ** beta)
def mec(q):
    return vot * t0 * alpha * beta * (q / C) ** beta
q_free = brentq(lambda q: q - (A - B * vot * travel(q)), 0, A)
q_opt = brentq(lambda q: q - (A - B * (vot * travel(q) + mec(q))),
               0, A)
e = env("[toll,info]=congestionprice(4000,50,0.5,0.15,4,2000,20);")
info = e["info"].data[0][0]
assert abs(info["qFree"][0, 0] - q_free) < 1e-6
assert abs(info["qOpt"][0, 0] - q_opt) < 1e-6
assert abs(e["toll"][0, 0] - mec(q_opt)) < 1e-9
assert info["qOpt"][0, 0] < info["qFree"][0, 0]
assert info["tOpt"][0, 0] < info["tFree"][0, 0]
assert info["welfareGain"][0, 0] > 0
assert abs(info["revenue"][0, 0]
           - e["toll"][0, 0] * q_opt) < 1e-6
# First-order identity: generalised cost at optimum prices the
# marginal trip exactly at inverse demand (A-q)/B.
gen_cost = vot * travel(q_opt) + e["toll"][0, 0]
assert abs(gen_cost - (A - q_opt) / B) < 1e-9

expect_error("congestionprice(4000,50,0.5,0.15,4,0,20);")   # C=0
expect_error("congestionprice(4000,-50,0.5,0.15,4,2000,20);")
expect_error("congestionprice(10,50,0.5,0.15,4,2000,20);")  # no demand
print("phase825 ok")
