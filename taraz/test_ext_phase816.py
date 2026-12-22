#!/usr/bin/env python3
"""Phase 816 tests: lwrflow Godunov/CTM. Hand-computed."""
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

# Uniform density 20, vf=60, rhojam=120: v=60*(1-1/6)=50,
# q=1000 veh/h, capacity=60*120/4=1800, rhoc=60. Uniform state is
# an exact steady state of the scheme (equal fluxes).
e = env("[rho,info]=lwrflow([20 20 20 20],60,120,0.5,0.005,10);")
assert np.allclose(e["rho"], [[20, 20, 20, 20]])
info = e["info"].data[0][0]
assert np.allclose(info["flow"], [[1000, 1000, 1000, 1000]])
assert np.allclose(info["speed"], [[50, 50, 50, 50]])
assert info["capacity"][0, 0] == 1800
assert info["criticalDensity"][0, 0] == 60
assert info["history"].shape == (11, 4)
assert abs(info["vehicles"][0, 0] - 40.0) < 1e-9  # 4*20*0.5

# Empty road upstream of a full jam: interface flux
# min(D(0)=0, S(120)=q(120)=0)=0; boundary fluxes also 0, so the
# state [0 120] is exactly stationary.
e = env("[rho,info]=lwrflow([0 120],60,120,1,0.01,5);")
assert np.allclose(e["rho"], [[0, 120]])

# One hand step: rho=[60 0], vf=60, rhojam=120, dx=1, dt=0.01.
# qmax=1800. Fluxes: left min(D(60)=1800,S(60)=1800)=1800;
# middle min(D(60)=1800,S(0)=1800)=1800; right min(D(0)=0,
# S(0)=1800)=0. rho1' = 60-0.01*(1800-1800)=60;
# rho2' = 0-0.01*(0-1800)=18.
e = env("[rho,info]=lwrflow([60 0],60,120,1,0.01,1);")
assert np.allclose(e["rho"], [[60, 18]]), e["rho"]

# Shock formation sanity: dense platoon behind empty road must
# stay within [0, rhojam] and spread downstream (last cell > 0).
e = env("[rho,info]=lwrflow([100 100 0 0 0 0],60,120,0.25,"
        "0.002,50);")
assert np.all(e["rho"] >= 0) and np.all(e["rho"] <= 120)
assert e["rho"][0, -1] > 0

expect_error("lwrflow([20 20],60,120,0.5,0.02,10);")  # CFL>1
expect_error("lwrflow([130],60,120,1,0.01,1);")       # rho>jam
expect_error("lwrflow([-1],60,120,1,0.01,1);")        # negative
expect_error("lwrflow([20],60,120,1,0.01,0);")        # steps
print("phase816 ok")
