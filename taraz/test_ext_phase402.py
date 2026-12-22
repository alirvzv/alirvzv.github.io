#!/usr/bin/env python3
"""Phase 402 tests: hmc. Known Gaussian target moments."""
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


# Target N([2,-1], diag(0.25, 1)).
src = ("logp = @(x) -0.5*((x(1)-2)^2/0.25 + (x(2)+1)^2); "
       "[s, info] = hmc(logp, [0; 0], 2000, 42, 0.15, 12, 400); ")
s = val(src + "x = s;", "x")
assert s.shape == (2000, 2)
mean, var = s.mean(axis=0), s.var(axis=0, ddof=1)
# MC error of the mean is ~sd/sqrt(ESS); ESS in the hundreds.
assert abs(mean[0] - 2.0) < 0.08
assert abs(mean[1] + 1.0) < 0.15
assert abs(var[0] - 0.25) < 0.07
assert abs(var[1] - 1.0) < 0.25
accept = float(val(src + "x = info.acceptRate;", "x")[0, 0])
assert 0.5 < accept <= 1.0
# Reproducible under the same seed.
assert np.array_equal(s, val(src + "x = s;", "x"))
# Correlated target: cov [[1, 0.9],[0.9, 1]], precision known.
# logp = -0.5/(1-0.81) * (x1^2 - 1.8 x1 x2 + x2^2)
src_c = ("logp = @(x) -0.5/0.19*(x(1)^2 - 1.8*x(1)*x(2) + x(2)^2); "
         "[s, info] = hmc(logp, [0; 0], 1500, 7, 0.12, 15, 400); ")
sc = val(src_c + "x = s;", "x")
corr = np.corrcoef(sc.T)[0, 1]
assert abs(corr - 0.9) < 0.08
assert np.all(np.abs(sc.mean(axis=0)) < 0.15)
expect_error("[s, i] = hmc(3, [0; 0], 100);")
expect_error("[s, i] = hmc(@(x) -sum(x.^2), [0; 0], 100, 1, -0.1);")
print("phase 402 hmc: all tests passed")
