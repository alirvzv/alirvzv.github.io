#!/usr/bin/env python3
"""Phase 509 tests: weibullfit.

Deterministic quantile samples from a known Weibull must be
recovered; the censored estimate must maximise the log-likelihood
recomputed independently here.
"""
import math

import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def loglik(beta, eta, t, failed):
    r = failed.sum()
    return (r * math.log(beta) - r * beta * math.log(eta)
            + (beta - 1) * np.sum(failed * np.log(t))
            - np.sum((t / eta) ** beta))


# Quantile sample, beta=2, eta=1000, n=200: recovery within a few %.
n = 200
u = (np.arange(1, n + 1) - 0.5) / n
t = 1000 * (-np.log(1 - u)) ** 0.5
src = "[b, e, s] = weibullfit([" + " ".join(f"{v:.6f}" for v in t) + "]);"
envv = env(src)
beta, eta = float(envv["b"][0, 0]), float(envv["e"][0, 0])
assert abs(beta - 2.0) < 0.08, beta
assert abs(eta - 1000) < 30, eta
s = envv["s"].data[0][0]
assert abs(float(s["B10"][0, 0])
           - eta * (-math.log(0.9)) ** (1 / beta)) < 1e-8
ci = s["ciBeta"][0]
assert ci[0] < beta < ci[1]
assert float(s["failures"][0, 0]) == n

# Censored sample: estimate beats perturbed parameters in the
# independently recomputed log-likelihood, and censoring the largest
# times pushes eta up versus treating them as failures.
t2 = np.array([120, 340, 560, 900, 1500, 2300, 3100, 4200], dtype=float)
f2 = np.array([1, 1, 1, 1, 1, 0, 0, 0], dtype=float)
src = ("[b, e, s] = weibullfit([120 340 560 900 1500 2300 3100 4200],"
       " [1 1 1 1 1 0 0 0]);")
envv = env(src)
beta, eta = float(envv["b"][0, 0]), float(envv["e"][0, 0])
ll0 = loglik(beta, eta, t2, f2)
for db, de in [(0.05, 0), (-0.05, 0), (0, 50), (0, -50), (0.05, 50)]:
    assert ll0 >= loglik(beta + db, eta + de, t2, f2) - 1e-9
assert abs(float(envv["s"].data[0][0]["logLik"][0, 0]) - ll0) < 1e-8
env_all = env("[b, e] = weibullfit([120 340 560 900 1500 2300 3100 4200]);")
assert eta > float(env_all["e"][0, 0])

# Exponential data (beta=1 quantiles): eta is the sample mean.
t3 = -500 * np.log(1 - u)
src = "[b, e] = weibullfit([" + " ".join(f"{v:.6f}" for v in t3) + "]);"
envv = env(src)
assert abs(float(envv["b"][0, 0]) - 1.0) < 0.05

expect_error("weibullfit([100 200], [1 0]);")       # one failure
expect_error("weibullfit([100 -5 300]);")
expect_error("weibullfit([100 200 300], [1 2 1]);")
print("test_ext_phase509: OK")
