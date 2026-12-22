#!/usr/bin/env python3
"""Phase 414 tests: bayesfactor. Independent evidence reference."""
import math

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


def log_evidence(X, y, tau2=100.0, a0=0.01, b0=0.01):
    n, p = X.shape
    Vn = np.linalg.inv(X.T @ X + np.eye(p) / tau2)
    mn = Vn @ X.T @ y
    an = a0 + n / 2
    bn = b0 + 0.5 * (y @ y - mn @ np.linalg.inv(Vn) @ mn)
    return (-0.5 * n * math.log(2 * math.pi)
            - 0.5 * p * math.log(tau2)
            + 0.5 * np.linalg.slogdet(Vn)[1]
            + a0 * math.log(b0) - an * math.log(bn)
            + math.lgamma(an) - math.lgamma(a0))


x = np.arange(1.0, 9.0)
y = 1 + 2 * x + 0.1 * np.sin(x)
X1 = np.column_stack([np.ones(8), x])
X2 = np.ones((8, 1))
ref = log_evidence(X1, y) - log_evidence(X2, y)

src = ("x = (1:8)'; y = 1 + 2*x + 0.1*sin(x); "
       "[logBF, info] = bayesfactor([ones(8,1) x], ones(8,1), y); ")
log_bf = float(val(src + "x = logBF;", "x")[0, 0])
assert abs(log_bf - ref) < 1e-9
assert log_bf > 5  # decisive for the slope model
assert float(val(src + "x = info.postProb1;", "x")[0, 0]) > 0.99
# Swapping the models negates logBF and complements the probability.
src_sw = ("x = (1:8)'; y = 1 + 2*x + 0.1*sin(x); "
          "[logBF, info] = bayesfactor(ones(8,1), [ones(8,1) x], y); ")
assert abs(float(val(src_sw + "x = logBF;", "x")[0, 0])
           + log_bf) < 1e-9
p1 = float(val(src + "x = info.postProb1;", "x")[0, 0])
p1_sw = float(val(src_sw + "x = info.postProb1;", "x")[0, 0])
assert abs(p1 + p1_sw - 1) < 1e-12
# Identical models: logBF exactly 0, posterior probability 1/2.
src_id = ("x = (1:8)'; y = 1 + 2*x; "
          "[logBF, info] = bayesfactor([ones(8,1) x], "
          "[ones(8,1) x], y); ")
assert float(val(src_id + "x = logBF;", "x")[0, 0]) == 0.0
assert abs(float(val(src_id + "x = info.postProb1;", "x")[0, 0])
           - 0.5) < 1e-15
# Pure-noise response: the simpler model must not lose badly;
# Occam penalty favours intercept-only (logBF for slope < 1).
rng = np.random.default_rng(0)
yn = rng.standard_normal(30)
xn = np.linspace(-1, 1, 30)
ref_n = log_evidence(np.column_stack([np.ones(30), xn]), yn) \
    - log_evidence(np.ones((30, 1)), yn)
assert ref_n < 1.0
yn_str = "[" + "; ".join(f"{v:.17g}" for v in yn) + "]"
src_n = (f"x = linspace(-1, 1, 30)'; y = {yn_str}; "
         "[logBF, info] = bayesfactor([ones(30,1) x], ones(30,1), y); ")
assert abs(float(val(src_n + "x = logBF;", "x")[0, 0]) - ref_n) < 1e-8
expect_error("[l, i] = bayesfactor([1;2], [1;2;3], [1;2]);")
expect_error("[l, i] = bayesfactor([1;2], [1;2], [1;2], -5);")
print("phase 414 bayesfactor: all tests passed")
