#!/usr/bin/env python3
"""Phase 295 tests: kalmanfilter.

Independent reference: the joint Gaussian log-likelihood of y built
directly from the state-space covariance recursion, and a scalar
random-walk filter recomputed by hand formulas here.  Smoothed
variance must not exceed filtered variance; NaN handling checked
against the same run with the observation simply predicted.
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
    return "[" + "; ".join(" ".join(
        "NaN" if np.isnan(v) else repr(float(v)) for v in row)
        for row in X) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Scalar random walk + noise, hand recursion.
rng = np.random.default_rng(8)
n = 50
y = np.cumsum(rng.normal(0, 0.3, n)) + rng.normal(0, 0.5, n)
q, r = 0.09, 0.25
src = (f"[xf, Pf, ll, info] = kalmanfilter({lit(y)}, 1, 1, {q}, "
       f"{r}, 0, 1); ")
xf = val(src + "x = xf;").ravel()
# Hand filter: prior at t=1 is N(0,1); then predict/update.
x_h, P_h = 0.0, 1.0
hand = []
ll_hand = 0.0
for t in range(n):
    if t > 0:
        P_h = P_h + q
    S = P_h + r
    K = P_h / S
    nu = y[t] - x_h
    ll_hand += -0.5 * (np.log(2 * np.pi) + np.log(S) + nu**2 / S)
    x_h = x_h + K * nu
    P_h = (1 - K) ** 2 * P_h + K ** 2 * r
    hand.append(x_h)
assert np.allclose(xf, hand, atol=1e-10)
assert abs(num(src + "x = ll;") - ll_hand) < 1e-8
Pf = np.array([val(src + f"x = Pf(:, :, {t});")[0, 0]
               for t in range(1, n + 1)])
Ps = np.array([val(src + f"x = info.smoothedCov(:, :, {t});")[0, 0]
               for t in range(1, n + 1)])
assert np.all(Ps <= Pf + 1e-12)
assert np.all(Pf > 0)
# Steady-state filtered variance: P solves P = (P+q)r/(P+q+r).
Pss = (-q + np.sqrt(q**2 + 4 * q * r)) / 2
assert abs(Pf[-1] - Pss) < 1e-6, (Pf[-1], Pss)
# Smoothed estimate closer to truth than raw y on average (MSE of
# innovations smaller than observation noise is not guaranteed;
# instead check smoothed != filtered in the interior).
xs = val(src + "x = info.smoothed;").ravel()
assert np.max(np.abs(xs[:-1] - xf[:-1])) > 1e-3
assert abs(xs[-1] - xf[-1]) < 1e-12

# Multivariate loglik vs joint Gaussian built directly.
A = np.array([[0.9, 0.1], [0.0, 0.8]])
Hm = np.array([[1.0, 0.0], [0.5, 1.0]])
Q = np.diag([0.1, 0.05])
R = np.diag([0.2, 0.3])
x0, P0 = np.array([1.0, -1.0]), np.eye(2) * 0.5
T = 12
# Mean and covariance of stacked y.
means, covs = [], []
mx, Px = x0.copy(), P0.copy()
state_means, state_covs = [], []
for t in range(T):
    if t > 0:
        mx = A @ mx
        Px = A @ Px @ A.T + Q
    state_means.append(mx)
    state_covs.append(Px)
# Cov(x_t, x_s) for t>=s: A^(t-s) P_s ... need cross terms:
# build joint state covariance via linear map from (x0, w_1..).
# Simpler: simulate the linear system symbolically with basis.
dim = 2 + 2 * (T - 1)
# x_t = A^t x0 + sum_{j<t} A^(t-1-j) w_{j+1}; noise cov diag(P0,Q..)
L = np.zeros((2 * T, dim))
noise_cov = np.zeros((dim, dim))
noise_cov[:2, :2] = P0
for j in range(T - 1):
    noise_cov[2 + 2 * j:4 + 2 * j, 2 + 2 * j:4 + 2 * j] = Q
Apow = [np.eye(2)]
for t in range(1, T):
    Apow.append(Apow[-1] @ A)
for t in range(T):
    L[2 * t:2 * t + 2, :2] = Apow[t]
    for j in range(t):
        L[2 * t:2 * t + 2, 2 + 2 * j:4 + 2 * j] = Apow[t - 1 - j]
joint_state_cov = L @ noise_cov @ L.T
Hbig = np.zeros((2 * T, 2 * T))
for t in range(T):
    Hbig[2 * t:2 * t + 2, 2 * t:2 * t + 2] = Hm
y_mean = np.concatenate([Hm @ m for m in state_means])
y_cov = Hbig @ joint_state_cov @ Hbig.T
for t in range(T):
    y_cov[2 * t:2 * t + 2, 2 * t:2 * t + 2] += R
rng2 = np.random.default_rng(1)
y_obs = rng2.multivariate_normal(y_mean, y_cov).reshape(T, 2)
src2 = (f"[xf, Pf, ll, info] = kalmanfilter({lit(y_obs)}, "
        f"{lit(A)}, {lit(Hm)}, {lit(Q)}, {lit(R)}, {lit(x0)}, "
        f"{lit(P0)}); x = ll;")
diff = y_obs.ravel() - y_mean
ll_joint = -0.5 * (len(diff) * np.log(2 * np.pi)
                   + np.linalg.slogdet(y_cov)[1]
                   + diff @ np.linalg.solve(y_cov, diff))
assert abs(num(src2) - ll_joint) < 1e-8, (num(src2), ll_joint)

# NaN observation: filtered state equals the prediction that step.
y_nan = y.copy()
y_nan[10] = np.nan
src3 = (f"[xf, Pf, ll, info] = kalmanfilter({lit(y_nan)}, 1, 1, "
        f"{q}, {r}, 0, 1); ")
assert num(src3 + "x = info.nMissing;") == 1
xf3 = val(src3 + "x = xf;").ravel()
pred3 = val(src3 + "x = info.predicted;").ravel()
assert abs(xf3[10] - pred3[10]) < 1e-12
assert np.isnan(val(src3 + "x = info.innovations;").ravel()[10])

expect_error("[xf, Pf] = kalmanfilter([1; 2], [1 0], 1, 0.1, 0.1, "
             "0, 1);")                                   # A not square
expect_error("[xf, Pf] = kalmanfilter([1; 2], 1, 1, -0.1, 0.1, "
             "0, 1);")                                   # Q not PSD
expect_error("[xf, Pf] = kalmanfilter([1; 2], 1, [1 1], 0.1, 0.1, "
             "0, 1);")                                   # H dims
print("phase 295 kalmanfilter: all tests passed")
