#!/usr/bin/env python3
"""Phase 298 tests: metropolis.

Known posteriors: standard normal (mean 0, sd 1, quantiles),
correlated bivariate normal (mean/covariance recovery), a
half-normal via -Inf outside support, seed reproducibility, and
ESS/MCSE sanity.
"""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


src = ("[samples, acc, info] = metropolis(@(x) -0.5*x(1)^2, 0, "
       "2.4, 8000, 'Seed', 3); ")
assert val(src + "x = size(samples);").ravel().tolist() == [8000, 1]
assert abs(num(src + "x = info.mean;")) < 0.08
assert abs(num(src + "x = info.sd;") - 1.0) < 0.08
q = val(src + "x = info.quantiles;").ravel()
assert abs(q[0] + 1.96) < 0.2 and abs(q[1]) < 0.1 \
    and abs(q[2] - 1.96) < 0.2
acc = num(src + "x = acc;")
assert 0.25 < acc < 0.65, acc
ess = num(src + "x = info.ess;")
assert 200 < ess <= 8000
assert abs(num(src + "x = info.mcse;")
           - num(src + "x = info.sd;") / np.sqrt(ess)) < 1e-12
# Seed reproducibility: identical first samples.
s_a = val(src + "x = samples(1:5);").ravel()
s_b = val("[samples, acc, info] = metropolis(@(x) -0.5*x(1)^2, 0, "
          "2.4, 8000, 'Seed', 3); x = samples(1:5);").ravel()
assert np.array_equal(s_a, s_b)

# Correlated bivariate normal: mean [1,-2], cov [[1,.8],[.8,2]].
# logpost = -0.5 (x-mu)' P (x-mu), P = inv(cov) computed here.
cov = np.array([[1.0, 0.8], [0.8, 2.0]])
P = np.linalg.inv(cov)
lp = (f"@(x) -0.5*({P[0,0]}*(x(1)-1)^2 + {2*P[0,1]}*(x(1)-1)*"
      f"(x(2)+2) + {P[1,1]}*(x(2)+2)^2)")
src2 = (f"[samples, acc, info] = metropolis({lp}, [0 0], "
        "[1.2 1.7], 12000, 'Seed', 5); ")
mean = val(src2 + "x = info.mean;").ravel()
assert np.allclose(mean, [1, -2], atol=0.12), mean
samples = val(src2 + "x = samples;")
assert np.allclose(np.cov(samples.T), cov, atol=0.25)
assert 0.1 < num(src2 + "x = acc;") < 0.7

# Truncated support: half-normal, all samples >= 0, mean sqrt(2/pi).
src3 = ("[samples, acc, info] = metropolis("
        "@(x) -0.5*x(1)^2 - 1e10*(x(1) < 0), 0.5, 1.5, 8000, "
        "'Seed', 7); ")
s3 = val(src3 + "x = samples;").ravel()
assert np.all(s3 >= 0)
assert abs(num(src3 + "x = info.mean;") - np.sqrt(2 / np.pi)) < 0.06

expect_error("[s, a] = metropolis(@(x) -0.5*x(1)^2, 0, -1, 1000);")
expect_error("[s, a] = metropolis(@(x) -0.5*x(1)^2, 0, 1, 50);")
expect_error("[s, a] = metropolis(3, 0, 1, 1000);")
expect_error("[s, a] = metropolis(@(x) -inf, 0, 1, 1000);")
print("phase 298 metropolis: all tests passed")
