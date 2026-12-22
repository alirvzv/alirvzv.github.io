#!/usr/bin/env python3
"""Phase 497 tests: greenlogistics. Hand-computed EOQ per mode."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Single mode, no carbon price: Q = sqrt(2*D*K/h)
# = sqrt(2*10000*500/2) = sqrt(5e6); cost = K*D/Q + h*Q/2 + v*D.
src = "[mode, cost, info] = greenlogistics(10000, 2, [500 1 2 400 0.5], 0); "
q = math.sqrt(5e6)
assert num(src + "x = mode;") == 1
assert abs(num(src + "x = info.bestQ;") - q) < 1e-9
assert abs(num(src + "x = cost;")
           - (500 * 10000 / q + q + 10000)) < 1e-6
# Emissions: 400 kg per shipment * D/Q shipments + 0.5*D.
assert abs(num(src + "x = info.bestEmissions;")
           - (400 * 10000 / q + 5000)) < 1e-6
# Carbon price enlarges the shipment: Q(pc) = sqrt(2*D*(K+pc*e)/h).
src = "[mode, cost, info] = greenlogistics(10000, 2, [500 1 2 400 0.5], 0.5); "
assert abs(num(src + "x = info.bestQ;")
           - math.sqrt(2 * 10000 * 700 / 2)) < 1e-9
# Mode flip: cheap dirty mode 1 wins without a carbon price, clean
# mode 2 wins at pc = 0.1 in the help example; CO2 saved positive.
src = ("[mode, cost, info] = greenlogistics(10000, 2, "
       "[500 1 2 400 0.5; 100 1.4 1 50 0.1], 0.1, 20); ")
assert num(src + "x = info.modeNoCarbonPrice;") == 1
assert num(src + "x = mode;") == 2
assert num(src + "x = info.co2Saved;") > 0
costs = val(src + "x = info.costPerMode;", "x").ravel()
assert abs(costs.min() - num(src + "x = cost;")) < 1e-9
expect_error("[mode] = greenlogistics(10000, 2, [500 1 2 400], 0.1);")
expect_error("[mode] = greenlogistics(-10000, 2, [500 1 2 400 0.5], 0.1);")
expect_error("[mode] = greenlogistics(10000, 2, [500 1 2 400 0.5], -0.1);")
print("phase 497 greenlogistics: all tests passed")
