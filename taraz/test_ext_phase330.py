#!/usr/bin/env python3
"""Phase 330 tests: emsrb. Littlewood / EMSR-b closed forms."""
import math
from statistics import NormalDist

from mr import run_source, EvalError

ND = NormalDist()


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Two classes = Littlewood: fares 100/40, mu1=20, sigma1=5.
# P(D1>y)=0.4 -> y = 20 + 5*Phi^-1(0.6) = 21.2667; limit2 = 50-y.
src = "[protect, limits, info] = emsrb([100 40], [20 50], [5 10], 50); "
y = 20 + 5 * ND.inv_cdf(0.6)
assert abs(val(src + "x = protect;", "x").ravel()[0] - y) < 1e-9
limits = val(src + "x = limits;", "x").ravel()
assert abs(limits[0] - 50) < 1e-12
assert abs(limits[1] - (50 - y)) < 1e-9
# Three classes, EMSR-b aggregate for j=2: fbar = (100*20+60*30)/50
# = 76; ratio 30/76; agg mu=50, sd=sqrt(25+64)=9.434;
# y2 = 50 + 9.434*Phi^-1(1-30/76).
src3 = ("[protect, limits] = emsrb([100 60 30], [20 30 60], "
        "[5 8 12], 80); ")
prot = val(src3 + "x = protect;", "x").ravel()
y1 = 20 + 5 * ND.inv_cdf(1 - 60 / 100)
y2 = 50 + math.sqrt(89) * ND.inv_cdf(1 - 30 / 76)
assert abs(prot[0] - y1) < 1e-9 and abs(prot[1] - y2) < 1e-9
assert prot[1] > prot[0]  # nested protections increase
lim3 = val(src3 + "x = limits;", "x").ravel()
assert lim3[0] == 80 and lim3[1] > lim3[2] > 0
# Deterministic demand: protect exactly mu1.
srcd = "[protect, limits] = emsrb([100 40], [20 50], [0 0], 50); "
assert val(srcd + "x = protect;", "x").ravel()[0] == 20
# Overbooking: showProb=1 -> no pad, A=C, no denied/spoilage.
src_o1 = ("[protect, limits, info] = emsrb([100 40], [20 50], "
          "[5 10], 50, 1, 150); ")
assert float(val(src_o1 + "x = info.authorized;", "x")[0, 0]) == 50
assert float(val(src_o1 + "x = info.expDenied;", "x")[0, 0]) == 0
# showProb=0.9, moderate denied cost -> pad > 0, limits vs A.
src_o2 = ("[protect, limits, info] = emsrb([100 40], [20 50], "
          "[5 10], 50, 0.9, 150); ")
A = float(val(src_o2 + "x = info.authorized;", "x")[0, 0])
assert A > 50
lim_o = val(src_o2 + "x = limits;", "x").ravel()
assert abs(lim_o[0] - A) < 1e-12
assert float(val(src_o2 + "x = info.expDenied;", "x")[0, 0]) > 0
# Astronomical denied cost -> no pad despite no-shows.
src_o3 = ("[protect, limits, info] = emsrb([100 40], [20 50], "
          "[5 10], 50, 0.9, 100000); ")
assert float(val(src_o3 + "x = info.authorized;", "x")[0, 0]) == 50
expect_error("p = emsrb([40 100], [20 50], [5 10], 50);")
expect_error("p = emsrb([100 40], [20], [5 10], 50);")
expect_error("p = emsrb([100 40], [20 50], [5 10], 50, 1.5, 10);")
print("phase 330 emsrb: all tests passed")
