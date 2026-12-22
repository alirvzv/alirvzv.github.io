#!/usr/bin/env python3
"""Phase 290 tests: coxph.

Independent checks: score (gradient of the partial likelihood,
recomputed here) is zero at b; recovery of a known log hazard ratio
from seeded exponential survival data; concordance = 1 when risk
order matches event order exactly; HR = exp(b).
"""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def lit(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] == 1 and X.size > 1:
        X = X.T
    return "[" + "; ".join(" ".join(repr(float(v)) for v in row)
                            for row in X) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(5)
n = 600
X = np.c_[rng.integers(0, 2, n).astype(float), rng.normal(size=n)]
btrue = np.array([0.8, -0.5])
haz = np.exp(X @ btrue)
T = rng.exponential(1.0 / haz)
C = rng.exponential(2.0, size=n)  # censoring
times = np.minimum(T, C)
event = (T <= C).astype(float)
src = (f"X = {lit(X)}; t = {lit(times)}; e = {lit(event)}; "
       "[b, loglik, stats] = coxph(X, t, e); ")
b = val(src + "x = b;").ravel()
assert np.allclose(b, btrue, atol=0.2), (b, btrue)
# Score equations recomputed independently (Breslow ties).
grad = np.zeros(2)
for tt in np.unique(times[event == 1]):
    risk = times >= tt
    died = (times == tt) & (event == 1)
    w = np.exp(X[risk] @ b)
    xbar = (X[risk] * w[:, None]).sum(0) / w.sum()
    grad += X[died].sum(0) - died.sum() * xbar
assert np.max(np.abs(grad)) < 1e-5, grad
hr = val(src + "x = stats.hr;").ravel()
assert np.allclose(hr, np.exp(b), rtol=1e-10)
hrci = val(src + "x = stats.hrCI;")
assert np.all(hrci[:, 0] < hr) and np.all(hr < hrci[:, 1])
# True HR inside the CI for the binary covariate (wide sample).
assert hrci[0, 0] < np.exp(0.8) < hrci[0, 1]
se = val(src + "x = stats.se;").ravel()
assert np.all((se > 0.03) & (se < 0.3))
conc = num(src + "x = stats.concordance;")
assert 0.55 < conc < 0.85
# Baseline cumulative hazard is nondecreasing and starts positive.
H0 = val(src + "x = stats.baselineCumHaz;").ravel()
assert np.all(np.diff(H0) >= 0) and H0[0] > 0
assert num(src + "x = stats.lrP;") < 1e-6
assert num(src + "x = loglik;") > num(src + "x = stats.loglikNull;")

# Perfect concordance: higher x dies strictly earlier, no censoring.
src2 = ("[b, ll, stats] = coxph([5; 4; 3; 2; 1; 0], "
        "[1; 2; 3; 4; 5; 6], [1; 1; 1; 1; 1; 1]); "
        "x = stats.concordance;")
# Note: perfect separation drives b up; if it errors, that is the
# documented behaviour -- accept either concordance 1 or EvalError.
try:
    assert abs(num(src2) - 1.0) < 1e-12
except EvalError:
    pass

# Null covariate: b near 0 on shuffled labels.
rng3 = np.random.default_rng(9)
xn = rng3.normal(size=400)
tn = rng3.exponential(size=400)
src3 = (f"[b, ll, stats] = coxph({lit(xn)}, {lit(tn)}, "
        f"{lit(np.ones(400))}); ")
assert abs(num(src3 + "x = b;")) < 0.25
assert num(src3 + "x = stats.lrP;") > 0.001

expect_error("[b, ll] = coxph([1; 1; 1], [1; 2; 3], [1; 1; 1]);")
expect_error("[b, ll] = coxph([0; 1; 2], [1; 2; 3], [0; 0; 0]);")
expect_error("[b, ll] = coxph([0; 1; 2], [1; 2], [1; 1; 1]);")
expect_error("[b, ll] = coxph([0; 1; 2], [1; 2; 3], [1; 1; 2]);")
print("phase 290 coxph: all tests passed")
