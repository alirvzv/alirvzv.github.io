#!/usr/bin/env python3
"""Phase 226 tests: inspopt / agereplace. Hand-computed."""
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

# T* = sqrt(2*50/(100*0.1)) = sqrt(10) = 3.16227766.
# cost = 50/T + 0.1*200 + 100*0.1*T/2 = 15.811388+20+15.811388.
e = env("[T,cost,info]=inspopt(0.1,50,100,200);")
assert abs(e["T"][0, 0] - np.sqrt(10)) < 1e-12
assert abs(e["cost"][0, 0] - 51.6227766) < 1e-6, e["cost"]
d = e["info"].data[0][0]
assert abs(d["inspectionRate"][0, 0]
           - d["downtimeRate"][0, 0]) < 1e-9
assert abs(d["expFailuresPerCycle"][0, 0]
           - 0.1 * np.sqrt(10)) < 1e-12

# Age replacement, beta=2, eta=100, cp=10, cf=100. Independent
# check: recompute the rate by numerical integration at the
# returned T and confirm no nearby age beats it, and that it
# beats run-to-failure cf/mean = 100/(100*Gamma(1.5)) = 1.12838.
e = env("[T,cost,info]=agereplace(2,100,10,100);")
T, cost = e["T"][0, 0], e["cost"][0, 0]
def rate(t):
    xs = np.linspace(0, t, 200001)
    R = np.exp(-(xs / 100.0) ** 2)
    cycle = np.trapz(R, xs)
    return (10 * R[-1] + 100 * (1 - R[-1])) / cycle
assert abs(rate(T) - cost) < 1e-4, (rate(T), cost)
assert cost < rate(T * 0.8) and cost < rate(T * 1.25)
assert cost < 100 / (100 * 0.886226925452758)  # Gamma(3/2)=sqrt(pi)/2
assert 0 < T < 100

# beta <= 1: no ageing, preventive replacement never pays.
e = env("[T,cost]=agereplace(1,100,10,100);")
assert np.isinf(e["T"][0, 0])
assert abs(e["cost"][0, 0] - 1.0) < 1e-12   # cf/eta for exponential

expect_error("inspopt(0,50,100,200);")      # lambda must be > 0
expect_error("inspopt(0.1,50,0,200);")      # cd must be > 0
expect_error("agereplace(2,100,100,10);")   # cf must exceed cp
expect_error("agereplace(-2,100,10,100);")  # beta must be > 0
print("phase226 ok")
