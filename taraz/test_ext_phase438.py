#!/usr/bin/env python3
"""Phase 438 tests: fuzzycontrol. Hand-computed firing/centroids."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Sugeno by hand at x=0: firing = [exp(-2), 1, exp(-2)] for
# centers [-1 0 1], width 0.5; consequents [-2 0 2] cancel -> y=0.
src = ("[y, f] = fuzzycontrol([-1 0 1], [-1 0 1], 0.5, [-2 0 2], "
       "'sugeno'); ")
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
f = np.asarray(val(src + "q = f;", "q"), dtype=float)
assert abs(y[1]) < 1e-12
assert abs(f[1, 0] - np.exp(-2)) < 1e-12 and abs(f[1, 1] - 1) < 1e-12
# At x=1: weights [exp(-8), exp(-2), 1], y = (2 - 2 exp(-8))/(1+exp(-2)+exp(-8))
want = (2 - 2 * np.exp(-8)) / (1 + np.exp(-2) + np.exp(-8))
assert abs(y[2] - want) < 1e-12
assert abs(y[0] + want) < 1e-12          # odd symmetry
# Monotone increasing control surface.
src = ("[y, f] = fuzzycontrol(linspace(-2, 2, 41), [-1 0 1], 0.5, "
       "[-2 0 2], 'sugeno'); ")
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
assert np.all(np.diff(y) > 0)
assert y[0] > -2 and y[-1] < 2           # bounded by consequents

# Mamdani: single rule -> centroid is the consequent centre exactly.
src = "[y, f] = fuzzycontrol(0.3, 0, 1, 5, 'mamdani', 2); "
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
assert abs(y[0] - 5.0) < 1e-9
# Two symmetric rules at midpoint -> centroid midway.
src = ("[y, f] = fuzzycontrol(0, [-1 1], 1, [-2 2], 'mamdani', 1); ")
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
assert abs(y[0]) < 1e-9
# Mamdani surface monotone and saturates inside consequent range.
src = ("[y, f] = fuzzycontrol(linspace(-3, 3, 25), [-1 0 1], 0.7, "
       "[-2 0 2], 'mamdani'); ")
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
assert np.all(np.diff(y) >= -1e-9)
assert abs(y[12]) < 1e-9 and y[-1] > 1.5 and y[0] < -1.5

expect_error("[y,f] = fuzzycontrol(0, [-1 1], 1, [-2], 'sugeno');")
expect_error("[y,f] = fuzzycontrol(0, [-1 1], -1, [-2 2], 'sugeno');")
expect_error("[y,f] = fuzzycontrol(0, [-1 1], 1, [-2 2], 'tsukamoto');")
print("phase 438 fuzzycontrol: all tests passed")
