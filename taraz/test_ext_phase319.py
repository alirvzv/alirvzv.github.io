#!/usr/bin/env python3
"""Phase 319 tests: fairshare. KKT / closed-form checks."""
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

# Identical retailers split Q equally (fair share), service equal.
src = "[x, cost, info] = fairshare([10 10], [2 2], 9, 1, 24); "
x = val(src + "x = x;", "x").ravel()
assert abs(x[0] - 12) < 1e-9 and abs(x[1] - 12) < 1e-9
sl = val(src + "x = info.serviceLevel;", "x").ravel()
assert abs(sl[0] - ND.cdf(1.0)) < 1e-9  # z = (12-10)/2 = 1
# lambda from KKT: Phi(z) = (p-lam)/(p+h) -> lam = p-(p+h)Phi(z).
lam = float(val(src + "x = info.lambda;", "x")[0, 0])
assert abs(lam - (9 - 10 * ND.cdf(1.0))) < 1e-6
# Expected shortage closed form: sigma*(phi(z)-z*(1-Phi(z))).
phi = math.exp(-0.5) / math.sqrt(2 * math.pi)
short = 2 * (phi - (1 - ND.cdf(1.0)))
es = val(src + "x = info.expShortage;", "x").ravel()
assert abs(es[0] - short) < 1e-9
# Abundant Q: unconstrained newsvendor fractile p/(p+h) = 0.9,
# x = mu + sigma*Phi^-1(0.9), leftover reported, lambda = 0.
src2 = "[x, cost, info] = fairshare(10, 2, 9, 1, 100); "
x2 = float(val(src2 + "x = x;", "x")[0, 0])
assert abs(x2 - (10 + 2 * ND.inv_cdf(0.9))) < 1e-9
assert float(val(src2 + "x = info.lambda;", "x")[0, 0]) == 0
assert abs(float(val(src2 + "x = info.leftover;", "x")[0, 0])
           - (100 - x2)) < 1e-9
# Scarce Q with unequal p: higher-p retailer gets higher service.
src3 = "[x, cost, info] = fairshare([10 10], [2 2], [19 9], 1, 20); "
x3 = val(src3 + "x = x;", "x").ravel()
assert abs(x3.sum() - 20) < 1e-6 and x3[0] > x3[1]
sl3 = val(src3 + "x = info.serviceLevel;", "x").ravel()
lam3 = float(val(src3 + "x = info.lambda;", "x")[0, 0])
# KKT for both: Phi(z_i) = (p_i-lam)/(p_i+h).
assert abs(sl3[0] - (19 - lam3) / 20) < 1e-6
assert abs(sl3[1] - (9 - lam3) / 10) < 1e-6
# Deterministic demand: allocate exactly mu when Q allows.
src4 = "[x, cost] = fairshare([5 7], [0 0], 9, 1, 12); "
x4 = val(src4 + "x = x;", "x").ravel()
assert abs(x4[0] - 5) < 1e-9 and abs(x4[1] - 7) < 1e-9
assert abs(float(val(src4 + "x = cost;", "x")[0, 0])) < 1e-9
expect_error("x = fairshare([10 10], [2], 9, 1, 20);")
expect_error("x = fairshare(10, 2, 0, 1, 20);")
expect_error("x = fairshare(10, 2, 9, 1, -5);")
print("phase 319 fairshare: all tests passed")
