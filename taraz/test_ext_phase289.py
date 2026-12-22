#!/usr/bin/env python3
"""Phase 289 tests: kaplanmeier. Hand-computed curve.

times = [1 2 3 4 5], event = [1 1 0 1 1]
 t=1: r=5 d=1 S=4/5=0.8
 t=2: r=4 d=1 S=0.8*3/4=0.6
 t=4: r=2 d=1 S=0.6*1/2=0.3
 t=5: r=1 d=1 S=0
median = 4 (first S<=0.5).  RMST to tau=5:
 1*1 + 0.8*1 + 0.6*2 + 0.3*1 = 3.3.
RMST to tau=4: 1 + 0.8 + 0.6*2 = 3.0.
Greenwood sum at t=2: 1/(5*4) + 1/(4*3) = 0.05+0.08333=0.13333;
log-log CI recomputed by hand formula in the test.
"""
import math

import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


src = ("[t, S, lo, hi, stats] = kaplanmeier([1; 2; 3; 4; 5], "
       "[1; 1; 0; 1; 1]); ")
assert val(src + "x = t;").ravel().tolist() == [0, 1, 2, 4, 5]
assert np.allclose(val(src + "x = S;").ravel(),
                   [1.0, 0.8, 0.6, 0.3, 0.0])
assert num(src + "x = stats.median;") == 4
assert abs(num(src + "x = stats.rmst;") - 3.3) < 1e-12
assert val(src + "x = stats.nRisk;").ravel().tolist() == [5, 5, 4, 2, 1]
assert num(src + "x = stats.events;") == 4
assert num(src + "x = stats.censored;") == 1

# Hand log-log CI at t=2 (S=0.6, Greenwood sum 2/15).
z = 1.959963984540054
gw = 1 / 20 + 1 / 12
se_ll = math.sqrt(gw) / abs(math.log(0.6))
theta = math.log(-math.log(0.6))
lo2 = math.exp(-math.exp(theta + z * se_ll))
hi2 = math.exp(-math.exp(theta - z * se_ll))
lo = val(src + "x = lo;").ravel()
hi = val(src + "x = hi;").ravel()
assert abs(lo[2] - lo2) < 1e-10 and abs(hi[2] - hi2) < 1e-10
assert np.all(lo <= val(src + "x = S;").ravel() + 1e-12)
assert np.all(hi >= val(src + "x = S;").ravel() - 1e-12)
# Median CI brackets the median (or is NaN above).
mci = val(src + "x = stats.medianCI;").ravel()
assert mci[0] <= 4
assert math.isnan(mci[1]) or mci[1] >= 4

# RMST with Tau, and RMST SE by the A_i formula computed by hand:
# tau=5: A at t=1: integral_1^5 S = 0.8+1.2+0.3=2.3; t=2: 1.2+0.3=1.5;
# t=4: 0.3; terms 1/20, 1/12, 1/(2*1)=0.5.
var = 2.3**2 / 20 + 1.5**2 / 12 + 0.3**2 * 0.5
assert abs(num(src + "x = stats.rmstSE;") - math.sqrt(var)) < 1e-10
src_tau = ("[t, S, lo, hi, stats] = kaplanmeier([1; 2; 3; 4; 5], "
           "[1; 1; 0; 1; 1], 'Tau', 4); x = stats.rmst;")
assert abs(num(src_tau) - 3.0) < 1e-12

# No censoring: KM is the empirical survival function.
src2 = ("[t, S] = kaplanmeier([1; 2; 3; 4], [1; 1; 1; 1]); x = S;")
assert np.allclose(val(src2).ravel(), [1, 0.75, 0.5, 0.25, 0])

# Ties: two events at t=2 out of 4 at risk.
src3 = "[t, S] = kaplanmeier([2; 2; 3; 4], [1; 1; 0; 1]); x = S;"
assert np.allclose(val(src3).ravel(), [1, 0.5, 0.0])

# Median not reached -> NaN.
src4 = ("[t, S, lo, hi, stats] = kaplanmeier([1; 2; 3], "
        "[1; 0; 0]); x = stats.median;")
assert math.isnan(num(src4))

expect_error("[t, S] = kaplanmeier([1; 2], [0; 0]);")       # no events
expect_error("[t, S] = kaplanmeier([1; 2], [1; 2]);")       # bad event
expect_error("[t, S] = kaplanmeier([-1; 2], [1; 1]);")      # neg time
expect_error("[t, S] = kaplanmeier([1; 2], [1; 1], 'Tau', 9);")
expect_error("[t, S] = kaplanmeier([1; 2], [1; 1], 'Alpha', 2);")
print("phase 289 kaplanmeier: all tests passed")
