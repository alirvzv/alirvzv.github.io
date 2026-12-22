#!/usr/bin/env python3
"""Phase 814 tests: renewableforecast.

A noiseless AR(1) series x' = 10 + 0.8 x must be recovered
exactly (coefficients and forecast); a constant series forecasts
itself with zero error; a daily sine must beat persistence in the
rolling backtest.
"""
import math

from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


x = [0.0]
for _ in range(59):
    x.append(10 + 0.8 * x[-1])
vec = "[" + " ".join(repr(v) for v in x) + "]"
fc, info = run(
    f"[fc, info] = renewableforecast({vec}, 4, 1);", "fc")
coef = info["coefficients"][0]
assert abs(coef[0] - 10) < 1e-8
assert abs(coef[1] - 0.8) < 1e-10
nxt = x[-1]
for k in range(4):
    nxt = 10 + 0.8 * nxt
    assert abs(fc[k, 0] - nxt) < 1e-7
assert field(info, "sigma") < 1e-8
assert field(info, "mae") < 1e-7
# Constant series.
fc, info = run(
    "[fc, info] = renewableforecast(50 * ones(1, 60), 6, 2);",
    "fc")
assert all(abs(v - 50) < 1e-9 for v in fc[:, 0])
assert field(info, "rmse") < 1e-9
# Daily sine: AR beats persistence; capacity clips the forecast.
fc, info = run(
    "[fc, info] = renewableforecast("
    "50 + 20 * sin(2 * pi * (1:240) / 24), 6, 0, 65);", "fc")
assert field(info, "skill") > 0
assert field(info, "mae") < field(info, "persistenceMae")
assert all(v <= 65 + 1e-12 for v in fc[:, 0])
assert all(v >= 0 for v in fc[:, 0])
lower, upper = info["lower"][0], info["upper"][0]
assert all(lower[k] <= fc[k, 0] <= upper[k] for k in range(6))
assert 1 <= field(info, "order") <= 5
expect_error("[f, i] = renewableforecast([1 2 3], 2);")
expect_error(
    "[f, i] = renewableforecast(ones(1, 60), 0);")
expect_error(
    "[f, i] = renewableforecast(ones(1, 60), 4, 11);")
print("phase 814 renewableforecast: all tests passed")
