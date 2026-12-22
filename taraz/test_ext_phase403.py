#!/usr/bin/env python3
"""Phase 403 tests: nuts. Known Gaussian target moments."""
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
       "[s, info] = nuts(logp, [0; 0], 1000, 42, 0.15, 250); ")
s = val(src + "x = s;", "x")
assert s.shape == (1000, 2)
mean, var = s.mean(axis=0), s.var(axis=0, ddof=1)
assert abs(mean[0] - 2.0) < 0.08
assert abs(mean[1] + 1.0) < 0.15
assert abs(var[0] - 0.25) < 0.08
assert abs(var[1] - 1.0) < 0.3
accept = float(val(src + "x = info.acceptStat;", "x")[0, 0])
assert accept > 0.7
depth = float(val(src + "x = info.meanDepth;", "x")[0, 0])
assert 0.5 <= depth <= 10
assert float(val(src + "x = info.divergences;", "x")[0, 0]) == 0
# Reproducible under the same seed.
assert np.array_equal(s, val(src + "x = s;", "x"))
# Correlated target cov [[1,0.9],[0.9,1]]: NUTS traverses the
# ridge without a hand-set trajectory length.
src_c = ("logp = @(x) -0.5/0.19*(x(1)^2 - 1.8*x(1)*x(2) + x(2)^2); "
         "[s, info] = nuts(logp, [0; 0], 1000, 7, 0.12, 250); ")
sc = val(src_c + "x = s;", "x")
assert abs(np.corrcoef(sc.T)[0, 1] - 0.9) < 0.08
assert np.all(np.abs(sc.mean(axis=0)) < 0.15)
expect_error("[s, i] = nuts(3, [0; 0], 100);")
expect_error("[s, i] = nuts(@(x) -sum(x.^2), [0; 0], 100, 1, 0);")
print("phase 403 nuts: all tests passed")
