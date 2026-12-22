#!/usr/bin/env python3
"""Phase 836 tests: pk1comp + pk2comp.

Oracles: hand values for IV bolus, Bateman peak time
ln(ka/ke)/(ka-ke), accumulation by superposition, and for two
compartments C(0)=dose/V1 plus AUC by fine trapezoid vs the
analytic dose/CL; k12=0 must collapse to one compartment.
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["conc"][0], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# IV: dose 100, V 10, ke 0.1 -> C(0)=10, C(10)=10/e, AUC=100.
conc, info = run("[conc, info] = pk1comp(100, 10, 0.1, 0, "
                 "[0 10 20]);")
assert abs(conc[0] - 10) < 1e-12
assert abs(conc[1] - 10 * math.exp(-1)) < 1e-12
assert abs(field(info, "aucInf") - 100) < 1e-9
assert abs(field(info, "clearance") - 1) < 1e-12
assert abs(field(info, "halfLife") - math.log(2) / 0.1) < 1e-12
assert field(info, "tmax") == 0

# Oral ka=1: peak at ln(10)/0.9 = 2.558; grid 0:0.01:12 finds it.
conc, info = run("[conc, info] = pk1comp(100, 10, 0.1, 1, "
                 "0:0.01:12);")
t_peak = math.log(10) / 0.9
assert abs(field(info, "tmax") - t_peak) < 0.02
expect_cmax = 100 * 1 / (10 * 0.9) * (
    math.exp(-0.1 * t_peak) - math.exp(-t_peak))
assert abs(field(info, "cmax") - expect_cmax) < 1e-3
assert conc[0] == 0

# Repeated IV every 24h, ke=0.1: trough before dose 2 is
# 10*exp(-2.4); just after dose 2 it is that plus 10.
conc, info = run("[conc, info] = pk1comp(100, 10, 0.1, 0, "
                 "[24], 24, 2);")
assert abs(conc[0] - (10 + 10 * math.exp(-2.4))) < 1e-12
assert abs(field(info, "aucInf") - 200) < 1e-9
assert abs(field(info, "cssAvg") - 100 / 24) < 1e-9

# ka == ke limit: C = dose*ka/V * t * exp(-ke t); at t=10, ka=ke=.1
# gives 100*0.1/10*10/e = 10/e.
conc, info = run("[conc, info] = pk1comp(100, 10, 0.1, 0.1, [10]);")
assert abs(conc[0] - 10 / math.e) < 1e-12

# Two compartments, hand-computed roots/coefficients:
# alpha=0.161414..., beta=0.018586..., A=9.20084, B=0.79916.
conc, info = run("[conc, info] = pk2comp(100, 10, 0.1, 0.05, "
                 "0.03, [0 10]);")
assert abs(conc[0] - 10) < 1e-9
assert abs(field(info, "alpha") - 0.16141428428542853) < 1e-12
assert abs(field(info, "beta") - 0.018585715714571502) < 1e-12
assert abs(conc[1] - 2.4951465460980535) < 1e-9
assert abs(field(info, "aucInf") - 100) < 1e-9
assert abs(field(info, "vss") - 10 * (1 + 0.05 / 0.03)) < 1e-9
assert abs(field(info, "mrt") - field(info, "vss")) < 1e-9
# Trapezoid AUC on a fine grid matches dose/CL (tail beyond 400
# is B/beta*exp(-beta*400) ~ 0).
conc, info = run("[conc, info] = pk2comp(100, 10, 0.1, 0.05, "
                 "0.03, 0:0.05:400);")
auc_num = 0.05 * (conc.sum() - 0.5 * (conc[0] + conc[-1]))
assert abs(auc_num - 100) < 0.05

# k12 = 0 collapses to one compartment with ke = k10.
conc, info = run("[conc, info] = pk2comp(100, 10, 0.1, 0, 0.03, "
                 "[0 10]);")
assert abs(conc[1] - 10 * math.exp(-1)) < 1e-9
assert abs(field(info, "coefB")) < 1e-9

expect_error("[conc, info] = pk1comp(100, 10, 0, 0, [0 1]);")
expect_error("[conc, info] = pk1comp(100, 10, 0.1, 0, [0 -1]);")
expect_error("[conc, info] = pk1comp(100, 10, 0.1, 0, [0 1], 0, 3);")
expect_error("[conc, info] = pk2comp(100, 10, 0.1, -0.05, 0.03, "
             "[0 1]);")
expect_error("[conc, info] = pk2comp(100, 10, 0.1, 0.05, 0.03);")
print("phase 836 pk1comp+pk2comp: all tests passed")
