#!/usr/bin/env python3
"""Phase 817 tests: webstersignal. Hand-computed."""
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

# q=[900 450], s=[1800 1800] -> y=[0.5 0.25], Y=0.75, L=10.
# C0=(15+5)/0.25=80. Greens: 70*[2/3 1/3]=[46.6667 23.3333].
# x_i = y_i*C/g_i = 0.5*80/46.6667 = 6/7 for both phases.
e = env("[c,g,info]=webstersignal([900 450],[1800 1800],10);")
assert abs(e["c"][0, 0] - 80.0) < 1e-9
assert np.allclose(e["g"], [[140 / 3, 70 / 3]])
info = e["info"].data[0][0]
assert np.allclose(info["y"], [[0.5, 0.25]])
assert abs(info["Y"][0, 0] - 0.75) < 1e-12
assert np.allclose(info["degreeSaturation"], [[6 / 7, 6 / 7]])
assert np.allclose(info["capacity"], [[1050, 525]])
# Webster delay phase 1 by hand: lam=46.6667/80=7/12, x=6/7,
# q=0.25 veh/s. uniform=80*(5/12)^2/(2*(1-0.5))=13.8889;
# random=(36/49)/(2*0.25*(1/7))=10.2857; total 24.1746.
assert abs(info["delay"][0, 0] - (13.8888888889 + 10.2857142857)) < 1e-6

# Fixed longer cycle 100: greens 90*[2/3 1/3]=[60 30],
# x=0.5*100/60=5/6, optimumCycle still reported as 80.
e = env("[c,g,info]=webstersignal([900 450],[1800 1800],10,100);")
assert e["c"][0, 0] == 100
assert np.allclose(e["g"], [[60, 30]])
info = e["info"].data[0][0]
assert abs(info["optimumCycle"][0, 0] - 80.0) < 1e-9
assert np.allclose(info["degreeSaturation"], [[5 / 6, 5 / 6]])

# Single phase: y=0.4, L=5 -> C0=12.5/0.6=20.8333, green=C-L.
e = env("[c,g]=webstersignal(720,1800,5);")
assert abs(e["c"][0, 0] - 12.5 / 0.6) < 1e-9
assert abs(e["g"][0, 0] - (12.5 / 0.6 - 5)) < 1e-9

expect_error("webstersignal([1800 900],[1800 1800],10);")  # Y>1
expect_error("webstersignal([900],[1800 1800],10);")       # sizes
expect_error("webstersignal([900 450],[1800 1800],10,10);")  # C<=L
expect_error("webstersignal([0 0],[1800 1800],10);")       # no flow
print("phase817 ok")
