#!/usr/bin/env python3
"""Phase 470 tests: distillation McCabe-Thiele, textbook values."""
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

# Benzene-toluene textbook case: alpha = 2.45, zF = 0.5,
# xD = 0.95, xB = 0.05, saturated-liquid feed (q = 1), R = 2.
src = "[N, info] = distillation(2.45, 0.5, 0.95, 0.05, 1, 2); "
# Pinch at x = zF = 0.5, y = 2.45*0.5/(1+1.45*0.5) = 0.710145.
y_pinch = 1.225 / 1.725
assert abs(num(src + "x = info.xPinch;") - 0.5) < 1e-12
assert abs(num(src + "x = info.yPinch;") - y_pinch) < 1e-12
# Rmin: slope (0.95-y_pinch)/0.45 = R/(R+1) -> Rmin = 1.1414.
m = (0.95 - y_pinch) / 0.45
assert abs(num(src + "x = info.Rmin;") - m / (1 - m)) < 1e-12
assert abs(num(src + "x = info.Rmin;") - 1.1414) < 1e-3
# Fenske: ln[(0.95/0.05)(0.95/0.05)]/ln(2.45) = ln(361)/ln(2.45).
assert abs(num(src + "x = info.NminFenske;")
           - math.log(361.0) / math.log(2.45)) < 1e-12
assert abs(num(src + "x = info.NminFenske;") - 6.572) < 1e-3
# Material balance: D/F = (0.5-0.05)/(0.95-0.05) = 0.5.
assert abs(num(src + "x = info.distillateFraction;") - 0.5) < 1e-12
assert abs(num(src + "x = info.bottomsFraction;") - 0.5) < 1e-12
# Stage count at R = 2: above Fenske minimum, near Gilliland.
n = num(src + "x = N;")
assert n == int(n) and 9 <= n <= 14, n
assert abs(num(src + "x = info.Nfractional;")
           - num(src + "x = info.Ngilliland;")) < 2.0
assert num(src + "x = info.Nfractional;") > num(
    src + "x = info.NminFenske;")
# Stage compositions: y1 = xD, x decreasing down the column,
# last x at or below xB, equilibrium relation on every stage.
xs = val(src + "x = info.xStages;", "x").ravel()
ys = val(src + "x = info.yStages;", "x").ravel()
assert len(xs) == int(n) and len(ys) == int(n)
assert abs(ys[0] - 0.95) < 1e-15
assert all(xs[i] > xs[i + 1] for i in range(len(xs) - 1))
assert xs[-1] <= 0.05 < xs[-2]
for x, y in zip(xs, ys):
    assert abs(y - 2.45 * x / (1 + 1.45 * x)) < 1e-12
feed = num(src + "x = info.feedStage;")
assert 2 <= feed <= n

# Total reflux limit: fractional stages approach the Fenske
# minimum (independent closed form).
src_tr = "[N, info] = distillation(2.45, 0.5, 0.95, 0.05, 1, 1e6); "
assert abs(num(src_tr + "x = info.Nfractional;")
           - math.log(361.0) / math.log(2.45)) < 0.05
# More reflux, fewer stages (monotone trade-off).
n_low_r = num("[N, info] = distillation(2.45, 0.5, 0.95, 0.05, 1, 1.3);"
              " x = N;")
assert n_low_r > n

# Saturated-vapour feed q = 0: pinch where y = zF on equilibrium,
# x_pinch = zF/(alpha-(alpha-1) zF) = 0.5/1.725 = 0.289855.
src_q0 = "[N, info] = distillation(2.45, 0.5, 0.95, 0.05, 0, 3); "
assert abs(num(src_q0 + "x = info.yPinch;") - 0.5) < 1e-9
assert abs(num(src_q0 + "x = info.xPinch;") - 0.5 / 1.725) < 1e-9
assert num(src_q0 + "x = info.Rmin;") > num(src + "x = info.Rmin;")

expect_error("[N, i] = distillation(2.45, 0.5, 0.95, 0.05, 1, 1.0);")
expect_error("[N, i] = distillation(0.9, 0.5, 0.95, 0.05, 1, 2);")
expect_error("[N, i] = distillation(2.45, 0.5, 0.4, 0.05, 1, 2);")
expect_error("[N, i] = distillation(2.45, 0.5, 0.95, 0.6, 1, 2);")
expect_error("[N, i] = distillation(2.45, 0.5, 0.95, 0.05, 1);")
print("phase 470 distillation: all tests passed")
