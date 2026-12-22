#!/usr/bin/env python3
"""Phase 466 tests: heatexchanger LMTD + NTU, hand-computed."""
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

# LMTD counterflow: dt1 = 100-40 = 60, dt2 = 60-20 = 40,
# LMTD = 20/ln(1.5) = 49.326...
src = "[lm, info] = heatexchanger('lmtd', 100, 60, 20, 40, 'counter'); "
assert abs(num(src + "x = lm;") - 20.0 / math.log(1.5)) < 1e-9
assert num(src + "x = info.dt1;") == 60
assert num(src + "x = info.dt2;") == 40
# Parallel: dt1 = 80, dt2 = 20 -> wait Tho-Tco = 60-40 = 20,
# LMTD = 60/ln(4) = 43.281.
srcp = "[lm, info] = heatexchanger('lmtd', 100, 60, 20, 40, 'parallel'); "
assert abs(num(srcp + "x = lm;") - 60.0 / math.log(4.0)) < 1e-9
# Equal end differences: LMTD equals that difference.
srce = "[lm, info] = heatexchanger('lmtd', 100, 80, 20, 40, 'counter'); "
assert abs(num(srce + "x = lm;") - 60.0) < 1e-12
# Sizing: UA = Q/LMTD, A = UA/U.
srcq = ("[lm, info] = heatexchanger('lmtd', 100, 60, 20, 40, "
        "'counter', 'Q', 100000, 'U', 500); ")
lm = 20.0 / math.log(1.5)
assert abs(num(srcq + "x = info.UA;") - 100000.0 / lm) < 1e-6
assert abs(num(srcq + "x = info.area;") - 100000.0 / lm / 500.0) < 1e-9

# NTU, balanced counterflow Cr = 1, NTU = 1: eps = NTU/(1+NTU)
# = 0.5, Q = 0.5*1000*100 = 50000, both outlets at 50, LMTD = 50,
# and Q = UA*LMTD exactly.
src2 = ("[Q, info] = heatexchanger('ntu', 100, 0, 1000, 1000, "
        "1000, 'counter'); ")
assert abs(num(src2 + "x = Q;") - 50000.0) < 1e-9
assert abs(num(src2 + "x = info.effectiveness;") - 0.5) < 1e-12
assert abs(num(src2 + "x = info.Tho;") - 50.0) < 1e-9
assert abs(num(src2 + "x = info.Tco;") - 50.0) < 1e-9
assert abs(num(src2 + "x = info.lmtd;") - 50.0) < 1e-9
assert abs(num(src2 + "x = info.NTU;") - 1.0) < 1e-12
assert abs(num(src2 + "x = info.Cr;") - 1.0) < 1e-12

# Parallel Cr = 1, NTU = 1: eps = (1 - exp(-2))/2 = 0.432332.
src3 = ("[Q, info] = heatexchanger('ntu', 100, 0, 1000, 1000, "
        "1000, 'parallel'); ")
eps_par = (1.0 - math.exp(-2.0)) / 2.0
assert abs(num(src3 + "x = info.effectiveness;") - eps_par) < 1e-12
assert abs(num(src3 + "x = Q;") - eps_par * 100000.0) < 1e-6

# Phase change on the cold side (Cc = inf, Cr = 0):
# eps = 1 - exp(-NTU) = 1 - exp(-1) = 0.632121.
src4 = ("[Q, info] = heatexchanger('ntu', 100, 20, 1000, inf, "
        "1000, 'counter'); ")
eps0 = 1.0 - math.exp(-1.0)
assert abs(num(src4 + "x = info.effectiveness;") - eps0) < 1e-12
assert abs(num(src4 + "x = Q;") - eps0 * 1000.0 * 80.0) < 1e-6
assert abs(num(src4 + "x = info.Tco;") - 20.0) < 1e-12
assert abs(num(src4 + "x = info.Tho;")
           - (100.0 - eps0 * 80.0)) < 1e-9

# Ordering at fixed NTU, 0 < Cr < 1: parallel < crossflow <
# counterflow effectiveness; and Q = UA*LMTD consistency for
# counterflow (independent cross-check of the two methods).
def eps_of(arr):
    s = (f"[Q, info] = heatexchanger('ntu', 100, 20, 2000, 3000, "
         f"4000, '{arr}'); ")
    return num(s + "x = info.effectiveness;"), s

e_par, _ = eps_of("parallel")
e_cross, _ = eps_of("crossflow")
e_counter, s_counter = eps_of("counter")
assert e_par < e_cross < e_counter, (e_par, e_cross, e_counter)
q_c = num(s_counter + "x = Q;")
lm_c = num(s_counter + "x = info.lmtd;")
assert abs(q_c - 4000.0 * lm_c) / q_c < 1e-9

# Energy balance on both streams.
tho = num(s_counter + "x = info.Tho;")
tco = num(s_counter + "x = info.Tco;")
assert abs(2000.0 * (100.0 - tho) - q_c) < 1e-6
assert abs(3000.0 * (tco - 20.0) - q_c) < 1e-6

expect_error("[lm, i] = heatexchanger('lmtd', 100, 60, 20, 110, "
             "'counter');")
expect_error("[lm, i] = heatexchanger('lmtd', 60, 100, 20, 40, "
             "'counter');")
expect_error("[Q, i] = heatexchanger('ntu', 20, 100, 1000, 1000, "
             "1000, 'counter');")
expect_error("[Q, i] = heatexchanger('ntu', 100, 20, -5, 1000, "
             "1000, 'counter');")
expect_error("[Q, i] = heatexchanger('ntu', 100, 20, 1000, 1000, "
             "1000, 'shell');")
expect_error("[Q, i] = heatexchanger('bogus', 1, 2);")
print("phase 466 heatexchanger: all tests passed")
