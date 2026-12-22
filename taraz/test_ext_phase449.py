#!/usr/bin/env python3
"""Phase 449 tests: callcenter. Erlang-A hand values + simulation."""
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

# Exact Erlang-A, c=1, lambda=mu=theta=1: death rate in state n is n,
# so pi_n is Poisson(1). P(wait) = 1-e^-1; abandonment probability =
# E[(N-1)+]/lambda = e^-1; occupancy = P(N>=1) = 1-e^-1;
# E[queue] = E[(N-1)+] = e^-1.
src = "info = callcenter(1, 1, 1, 1, 2000, 3); "
assert abs(num(src + "x = info.analyticAbandon;")
           - math.exp(-1)) < 1e-9
assert abs(num(src + "x = info.analyticWaitProb;")
           - (1 - math.exp(-1))) < 1e-9
assert abs(num(src + "x = info.analyticOccupancy;")
           - (1 - math.exp(-1))) < 1e-9
assert abs(num(src + "x = info.analyticAvgQueue;")
           - math.exp(-1)) < 1e-9
# Simulation tracks theory on a long seeded run.
src2 = "info = callcenter(2, 1, 3, 0.5, 60000, 7, 0.1); "
assert abs(num(src2 + "x = info.abandonRate;")
           - num(src2 + "x = info.analyticAbandon;")) < 0.02
assert abs(num(src2 + "x = info.occupancy;")
           - num(src2 + "x = info.analyticOccupancy;")) < 0.02
assert num(src2 + "x = info.answered + info.abandoned;") == 60000
assert 0 < num(src2 + "x = info.serviceLevel;") < 1
# theta = 0: nobody abandons, exactly.
src3 = "info = callcenter(2, 1, 3, 0, 5000, 7); "
assert num(src3 + "x = info.abandoned;") == 0
assert num(src3 + "x = info.analyticAbandon;") == 0
# Seeded reproducibility.
a = num("info = callcenter(2, 1, 3, 0.5, 5000, 11); x = info.asa;")
b = num("info = callcenter(2, 1, 3, 0.5, 5000, 11); x = info.asa;")
assert a == b
# Unstable without abandonment: analytic measures are NaN.
assert math.isnan(num(
    "info = callcenter(5, 1, 3, 0, 100, 1); x = info.analyticAbandon;"))
expect_error("info = callcenter(0, 1, 3);")
expect_error("info = callcenter(2, 1, 0);")
expect_error("info = callcenter(2, 1, 3, -0.5);")
print("phase 449 callcenter: all tests passed")
