#!/usr/bin/env python3
"""Phase 468 tests: pumpcurve operating point, hand-computed."""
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

# Single pump: 50 - 2000 Q^2 = 10 + 3000 Q^2 -> Q^2 = 40/5000,
# Q = 0.0894427, H = 10 + 3000*0.008 = 34.
src = "[Qop, Hop, info] = pumpcurve(50, 2000, 10, 3000, 'Efficiency', 0.75); "
q = math.sqrt(40.0 / 5000.0)
assert abs(num(src + "x = Qop;") - q) < 1e-12
assert abs(num(src + "x = Hop;") - 34.0) < 1e-12
# Both curves pass through the operating point.
assert abs(50 - 2000 * q ** 2 - 34.0) < 1e-12
p_hyd = 1000 * 9.81 * q * 34.0
assert abs(num(src + "x = info.hydraulicPower;") - p_hyd) < 1e-6
assert abs(num(src + "x = info.shaftPower;") - p_hyd / 0.75) < 1e-6
assert abs(num(src + "x = info.runoutFlow;")
           - math.sqrt(50.0 / 2000.0)) < 1e-12
assert num(src + "x = info.shutoffHead;") == 50

# Two in parallel: H = 50 - 500 Q^2 -> Q^2 = 40/3500, H = 44.2857.
srcp = ("[Qop, Hop, info] = pumpcurve(50, 2000, 10, 3000, "
        "'Pumps', 2); ")
qp = math.sqrt(40.0 / 3500.0)
assert abs(num(srcp + "x = Qop;") - qp) < 1e-12
assert abs(num(srcp + "x = Hop;") - (10 + 3000 * qp ** 2)) < 1e-12
assert num(srcp + "x = Qop;") > q  # parallel adds flow

# Two in series: H = 100 - 4000 Q^2 -> Q^2 = 90/7000, H = 48.5714.
srcs = ("[Qop, Hop, info] = pumpcurve(50, 2000, 10, 3000, "
        "'Pumps', 2, 'Config', 'series'); ")
qs = math.sqrt(90.0 / 7000.0)
assert abs(num(srcs + "x = Qop;") - qs) < 1e-12
assert abs(num(srcs + "x = Hop;") - (10 + 3000 * qs ** 2)) < 1e-12
assert num(srcs + "x = info.shutoffHead;") == 100
assert num(srcs + "x = Hop;") > 34.0  # series adds head

# Efficiency table interpolated at the operating flow:
# q = 0.0894427 between (0.05, 0.70) and (0.10, 0.80).
srct = ("[Qop, Hop, info] = pumpcurve(50, 2000, 10, 3000, "
        "'Efficiency', [0 0.5; 0.05 0.7; 0.1 0.8; 0.15 0.75]); ")
eta = 0.7 + 0.1 * (q - 0.05) / 0.05
assert abs(num(srct + "x = info.efficiency;") - eta) < 1e-12
assert abs(num(srct + "x = info.shaftPower;") - p_hyd / eta) < 1e-6

# Pure friction system (Hstatic = 0) and density scaling of power.
src0 = "[Qop, Hop, info] = pumpcurve(50, 2000, 0, 3000, 'Density', 850); "
q0 = math.sqrt(50.0 / 5000.0)
assert abs(num(src0 + "x = Qop;") - q0) < 1e-12
assert abs(num(src0 + "x = info.hydraulicPower;")
           - 850 * 9.81 * q0 * (3000 * q0 ** 2)) < 1e-6

expect_error("[Qop, Hop] = pumpcurve(10, 2000, 50, 3000);")
expect_error("[Qop, Hop] = pumpcurve(50, 0, 10, 3000);")
expect_error("[Qop, Hop] = pumpcurve(50, 2000, 10, -1);")
expect_error("[Qop, Hop] = pumpcurve(50, 2000, 10, 3000, "
             "'Efficiency', 1.5);")
expect_error("[Qop, Hop] = pumpcurve(50, 2000, 10, 3000, "
             "'Config', 'mixed');")
expect_error("[Qop, Hop] = pumpcurve(50, 2000, 10);")
print("phase 468 pumpcurve: all tests passed")
