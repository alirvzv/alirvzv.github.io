#!/usr/bin/env python3
"""Phase 712 tests: echo_cancel. Known echo path 0.5 at lag 2."""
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

# Microphone = 0.5 * reference delayed by 2 samples.  NLMS must
# recover w(3) = 0.5 (1-based tap 3), leave the other taps near
# zero, and drive the residual to numerical silence.
src = ("n = 4000; "
       "x = (mod(sin(12.9898*(1:n))*43758.5453,1)-0.5)'; "
       "d = zeros(n,1); d(3:n) = 0.5*x(1:n-2); "
       "[y, w, info] = echo_cancel(d, x, 'Length', 16); ")
assert abs(num(src + "x = w(3);") - 0.5) < 0.01
assert abs(num(src + "x = w(1);")) < 0.01
assert abs(num(src + "x = w(10);")) < 0.01
assert num(src + "x = info.erleDb;") > 40
assert num(src + "x = sqrt(mean(y(2000:n).^2));") < 1e-6
assert num(src + "x = numel(y);") == 4000
# Two-tap echo path: 0.6 at lag 1, -0.3 at lag 5.
src2 = ("n = 6000; "
        "x = (mod(sin(12.9898*(1:n))*43758.5453,1)-0.5)'; "
        "d = zeros(n,1); d(2:n) = 0.6*x(1:n-1); "
        "d(6:n) = d(6:n) - 0.3*x(1:n-5); "
        "[y, w, info] = echo_cancel(d, x, 'Length', 32); ")
assert abs(num(src2 + "x = w(2);") - 0.6) < 0.02
assert abs(num(src2 + "x = w(6);") + 0.3) < 0.02
assert num(src2 + "x = info.erleDb;") > 30
expect_error("echo_cancel(sin(1:100), sin(1:90));")
expect_error("echo_cancel(sin(1:100), sin(1:100), 'Mu', 2.5);")
print("phase 712 echo_cancel: all tests passed")
