#!/usr/bin/env python3
"""Phase 721 tests: kalmanrobot. Hand-computed expected values."""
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


# Exact straight line: v=1, dt=1, exact fixes, no process noise.
# Prediction is exact, innovation zero, final x = 3.
src = ("[state, info] = kalmanrobot([1 0; 1 0; 1 0], "
       "[1 0; 2 0; 3 0], 'ProcessNoise', 0, "
       "'MeasurementNoise', 0.001); ")
assert abs(num(src + "x = state(end,1);") - 3) < 1e-9
assert abs(num(src + "x = state(end,2);")) < 1e-9
assert num(src + "x = info.innovation(1);") < 1e-9
# Arc motion: v=1, omega=pi/2, dt=1 from heading 0 ends at
# (sin(pi/2)/(pi/2), (1-cos(pi/2))/(pi/2)) = (2/pi, 2/pi),
# heading pi/2.  No measurement (NaN row): pure prediction.
src2 = ("[state, info] = kalmanrobot([1 pi/2], [NaN NaN], "
        "'ProcessNoise', 0); ")
assert abs(num(src2 + "x = state(end,1);") - 2 / math.pi) < 1e-12
assert abs(num(src2 + "x = state(end,2);") - 2 / math.pi) < 1e-12
assert abs(num(src2 + "x = state(end,3);") - math.pi / 2) < 1e-12
# A fix shrinks covariance; dead reckoning grows it.
fix = num("[state, info] = kalmanrobot([0 0], [0 0], "
          "'InitialCovariance', 1, 'ProcessNoise', 0, "
          "'MeasurementNoise', 0.01); x = info.covarianceTrace(end);")
dead = num("[state, info] = kalmanrobot([0 0], [NaN NaN], "
           "'InitialCovariance', 1, 'ProcessNoise', 0.1); "
           "x = info.covarianceTrace(end);")
assert fix < 3 < dead
# Noisy fix pulls the estimate toward it but not all the way when
# the prior is tight: prior x=0 var 0.01, fix x=1 var 0.01 gives
# posterior mean exactly 0.5 (equal weights, no motion).
src3 = ("[state, info] = kalmanrobot([0 0], [1 0], "
        "'InitialCovariance', [0.01 0.01 0.01], 'ProcessNoise', 0, "
        "'MeasurementNoise', 0.01); ")
assert abs(num(src3 + "x = state(end,1);") - 0.5) < 1e-9
# NIS for that step by hand: innovation 1, S = 0.02 in x, 0 in y
# contribution, NIS = 1/0.02 = 50.
assert abs(num(src3 + "x = info.nis(1);") - 50) < 1e-6
expect_error("kalmanrobot([1 0], [1 0; 2 0]);")
expect_error("kalmanrobot([1 0 0], [1 0]);")
expect_error("kalmanrobot([1 0], [1 0], 'Dt', 0);")
print("phase 721 kalmanrobot: all tests passed")
