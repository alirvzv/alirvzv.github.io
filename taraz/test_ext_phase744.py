#!/usr/bin/env python3
"""Phase 744 tests: fractionalft. Analytic FrFT references."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


base = ("n = 128; t = ((0:n-1) - (n-1)/2) * sqrt(2*pi/n); "
        "x = exp(-t.^2/2) .* cos(2*t); ")
t = (np.arange(128) - 63.5) * np.sqrt(2 * np.pi / 128)
x = np.exp(-t ** 2 / 2) * np.cos(2 * t)
# alpha = 0: identity.  alpha = 2: reversal.
r = run_source(base + "[y, u, info] = fractionalft(x, 0);")
assert np.allclose(r.env["y"].ravel(), x, atol=1e-12)
r = run_source(base + "[y, u, info] = fractionalft(x, 2);")
assert np.allclose(r.env["y"].ravel(), x[::-1], atol=1e-12)
# alpha = 1: unitary FT; analytic value 0.5*(g(u-2)+g(u+2)).
r = run_source(base + "[y, u, info] = fractionalft(x, 1);")
ya = 0.5 * (np.exp(-(t - 2) ** 2 / 2) + np.exp(-(t + 2) ** 2 / 2))
assert np.linalg.norm(r.env["y"].ravel() - ya) / np.linalg.norm(ya) < 0.02
# Gaussian is an eigenfunction: shape preserved at alpha = 0.5,
# energy preserved (Parseval).
r = run_source("n = 128; t = ((0:n-1) - (n-1)/2) * sqrt(2*pi/n); "
               "x = exp(-t.^2/2); [y, u, info] = fractionalft(x, 0.5);")
g = np.exp(-t ** 2 / 2)
assert np.linalg.norm(np.abs(r.env["y"].ravel()) - g) / np.linalg.norm(g) < 1e-6
assert abs(float(r.env["info"].data[0][0]["energyRatio"][0, 0]) - 1.0) < 1e-9
# Additivity: F^0.5 then F^0.5 equals F^1 on a smooth signal.
r = run_source(base + "[y1, u, info] = fractionalft(x, 0.5);"
               "[y2, u, info] = fractionalft(y1, 0.5);"
               "[y, u, info] = fractionalft(x, 1);")
assert np.linalg.norm(r.env["y2"].ravel() - r.env["y"].ravel()) \
    / np.linalg.norm(r.env["y"]) < 0.02
# Period 4: alpha = 4.5 equals alpha = 0.5.
r = run_source(base + "[ya, u, info] = fractionalft(x, 4.5);"
               "[yb, u, info] = fractionalft(x, 0.5);")
assert np.allclose(r.env["ya"], r.env["yb"], atol=1e-10)
expect_error("[y, u, info] = fractionalft([1 2], 0.5);")
print("phase 744 fractionalft: all tests passed")
