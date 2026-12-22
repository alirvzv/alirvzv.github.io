#!/usr/bin/env python3
"""Phase 312 tests: pidtune (IMC/SIMC)."""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Plant 2/(10s+1): K=2, tau=10, theta=0 exactly (first order).
# wc=0.5 -> lambda=2 -> Kp = 10/(2*2) = 2.5, Ti = min(10, 8)
# = 8, Ki = 2.5/8 = 0.3125, Td = 0.
src = "c = pidtune(tf(2, [10 1]), 'pi', 0.5); "
assert abs(num(src + "x = c.K;") - 2) < 1e-9
assert abs(num(src + "x = c.Tau;") - 10) < 0.05
assert abs(num(src + "x = c.Theta;")) < 0.05
assert abs(num(src + "x = c.Kp;") - 2.5) < 0.02
assert abs(num(src + "x = c.Ti;") - 8) < 0.1
assert abs(num(src + "x = c.Ki;") - 0.3125) < 0.01
assert abs(num(src + "x = c.Kd;")) < 1e-9
# Multi-output form agrees.
got = val("[Kp, Ki, Kd, c] = pidtune(tf(2, [10 1]), 'pi', "
          "0.5); x = [Kp Ki Kd];")
assert np.allclose(got.ravel(), [2.5, 0.3125, 0], atol=0.02)
# Faster wc -> larger Kp (lambda smaller): wc=2, lambda=0.5,
# Kp = 10/(2*0.5) = 10.
assert abs(num("c = pidtune(tf(2, [10 1]), 'pi', 2); "
               "x = c.Kp;") - 10) < 0.1
# Second-order plant 1/(s+1)^2: FOPDT fit has theta > 0, so
# PID gets Kd > 0 and Tf = Td/10.
src = "c = pidtune(tf(1, [1 2 1]), 'pid'); "
theta = num(src + "x = c.Theta;")
tau = num(src + "x = c.Tau;")
assert theta > 0.1 and tau > 0.5
# Two-point fit sanity: theta + tau ~ t63 = 2.15 for (s+1)^-2
# (1-(1+t)e^-t = 0.632 at t ~ 2.15).
assert abs(theta + tau - 2.15) < 0.1
kd = num(src + "x = c.Kd;")
td = num(src + "x = c.Td;")
tf_ = num(src + "x = c.Tf;")
assert kd > 0 and abs(td - theta / 2) < 1e-9
assert abs(tf_ - td / 10) < 1e-12
# Closed loop with the tuned PI on 2/(10s+1) is stable with
# the IMC time constant: characteristic 10s^2+(1+2Kp)s+2Ki... 
# poles from the returned gains must be in the LHP.
kp = num("c = pidtune(tf(2, [10 1]), 'pi', 0.5); x = c.Kp;")
ki = num("c = pidtune(tf(2, [10 1]), 'pi', 0.5); x = c.Ki;")
poles = np.roots([10, 1 + 2 * kp, 2 * ki])
assert np.all(poles.real < 0)
# 'p' type: Ki = Kd = 0.
src = "c = pidtune(tf(2, [10 1]), 'p', 0.5); x = [c.Ki c.Kd];"
assert np.allclose(val(src), [[0, 0]])

expect_error("c = pidtune(tf(1, [1 0]), 'pi');")
expect_error("c = pidtune(tf(1, [1 -1]), 'pi');")
expect_error("c = pidtune(tf(1, [1 1]), 'bogus');")
expect_error("c = pidtune(tf(1, [1 1]), 'pi', -1);")
print("phase 312 pidtune: all tests passed")
