#!/usr/bin/env python3
"""Phase 404 tests: slice. Gaussian and exponential targets."""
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


# Target N([1,-2], diag(1, 4)).
src = ("logp = @(x) -0.5*((x(1)-1)^2 + (x(2)+2)^2/4); "
       "[s, info] = slice(logp, [0; 0], 4000, 42, 1, 500); ")
s = val(src + "x = s;", "x")
assert s.shape == (4000, 2)
mean, var = s.mean(axis=0), s.var(axis=0, ddof=1)
assert abs(mean[0] - 1.0) < 0.12
assert abs(mean[1] + 2.0) < 0.25
assert abs(var[0] - 1.0) < 0.25
assert abs(var[1] - 4.0) < 1.2
assert np.array_equal(s, val(src + "x = s;", "x"))
# Exponential(1) on x > 0: hard boundary at 0, mean 1, var 1.
# log(x(1)>0) is 0 inside the support and -Inf outside.
src_e = ("logp = @(x) log(x(1) > 0) - x(1); "
         "[s, info] = slice(logp, 0.5, 4000, 3, 1, 500); ")
se = val(src_e + "x = s;", "x").ravel()
assert np.all(se > 0)
assert abs(se.mean() - 1.0) < 0.12
assert abs(se.var(ddof=1) - 1.0) < 0.35
# Per-coordinate widths are accepted.
src_w = ("logp = @(x) -0.5*((x(1)-1)^2 + (x(2)+2)^2/4); "
         "[s, info] = slice(logp, [0; 0], 500, 1, [1 2], 100); ")
assert val(src_w + "x = s;", "x").shape == (500, 2)
expect_error("[s, i] = slice(3, [0; 0], 100);")
expect_error("[s, i] = slice(@(x) -sum(x.^2), [0; 0], 100, 1, -1);")
print("phase 404 slice: all tests passed")
