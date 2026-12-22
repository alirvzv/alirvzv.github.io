#!/usr/bin/env python3
"""Phase 775 tests: nelsonsiegel yield-curve fit.

Reference: an exact Nelson-Siegel curve with beta = [0.05, -0.02,
0.01], lambda = 1.5 generated here from the defining formula; the
fit must recover the parameters and interpolate exactly.  Forward
rates are checked against the analytic forward formula.
"""
import math

from mr import run_source, EvalError


def ns_yield(tau, beta, lam):
    x = tau / lam
    l1 = (1 - math.exp(-x)) / x
    return beta[0] + beta[1] * l1 + beta[2] * (l1 - math.exp(-x))


def run(src):
    env = run_source(src).env
    return env["yhat"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


beta_true = [0.05, -0.02, 0.01]
lam_true = 1.5
taus = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30]
yields = [ns_yield(t, beta_true, lam_true) for t in taus]
tau_src = "[" + " ".join(map(str, taus)) + "]"
y_src = "[" + " ".join(repr(v) for v in yields) + "]"
yhat, info = run(f"[yhat, info] = nelsonsiegel({tau_src}, {y_src});")
beta = [float(v) for v in info["beta"][0]]
for got, expected in zip(beta, beta_true):
    assert abs(got - expected) < 1e-6, (got, expected)
assert abs(field(info, "lambda") - lam_true) < 1e-4
assert field(info, "rmse") < 1e-10
assert abs(field(info, "shortRate") - 0.03) < 1e-6
assert abs(field(info, "longRate") - 0.05) < 1e-6
for got, expected in zip([float(v) for v in yhat[0]], yields):
    assert abs(got - expected) < 1e-9
# Forward rate at tau=2 from the analytic formula.
x = 2.0 / lam_true
fwd_true = (beta_true[0] + beta_true[1] * math.exp(-x)
            + beta_true[2] * x * math.exp(-x))
fwd = [float(v) for v in info["forwardRates"][0]]
assert abs(fwd[3] - fwd_true) < 1e-6
# Evaluation grid: exact curve values at new maturities.
yhat, _ = run(f"[yhat, info] = nelsonsiegel({tau_src}, {y_src},"
              " [0.75 4 15]);")
for got, t in zip([float(v) for v in yhat[0]], (0.75, 4, 15)):
    assert abs(got - ns_yield(t, beta_true, lam_true)) < 1e-8
# Humped curve (beta2 dominant) also recovers.
beta2 = [0.04, 0.01, -0.03]
yields2 = [ns_yield(t, beta2, 0.8) for t in taus]
y_src2 = "[" + " ".join(repr(v) for v in yields2) + "]"
_, info = run(f"[yhat, info] = nelsonsiegel({tau_src}, {y_src2});")
assert field(info, "rmse") < 1e-10
assert abs(field(info, "lambda") - 0.8) < 1e-4
expect_error("[yhat, info] = nelsonsiegel([1 2 3], [0.03 0.04"
             " 0.05]);")
expect_error("[yhat, info] = nelsonsiegel([0 1 2 3], [0.03 0.04"
             " 0.05 0.05]);")
expect_error("[yhat, info] = nelsonsiegel([1 2 3 4], [0.03 0.04"
             " 0.05]);")
print("phase 775 nelsonsiegel: all tests passed")
