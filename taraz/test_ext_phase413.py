#!/usr/bin/env python3
"""Phase 413 tests: kalmansmoother. Hand recursions + EM ascent."""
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


# Scalar local level, Q=0.1, R=0.5, x0=0, P0=10: independent
# filter/smoother recursions written out here.
y = np.array([1.0, 1.2, 0.9, 1.4, 1.8, 2.1])
Q, R, x_pred, P_pred = 0.1, 0.5, 0.0, 10.0
xf, Pf, xp, Pp = [], [], [], []
ll = 0.0
for t in range(len(y)):
    xp.append(x_pred); Pp.append(P_pred)
    S = P_pred + R
    innov = y[t] - x_pred
    ll += -0.5 * (math.log(2 * math.pi * S) + innov ** 2 / S)
    K = P_pred / S
    xf.append(x_pred + K * innov)
    Pf.append(P_pred * (1 - K))
    x_pred, P_pred = xf[-1], Pf[-1] + Q
xs, Ps = [0.0] * len(y), [0.0] * len(y)
xs[-1], Ps[-1] = xf[-1], Pf[-1]
for t in range(len(y) - 2, -1, -1):
    J = Pf[t] / Pp[t + 1]
    xs[t] = xf[t] + J * (xs[t + 1] - xp[t + 1])
    Ps[t] = Pf[t] + J ** 2 * (Ps[t + 1] - Pp[t + 1])

src = ("y = [1; 1.2; 0.9; 1.4; 1.8; 2.1]; "
       "[xs, Ps, info] = kalmansmoother(y, 'Q', 0.1, 'R', 0.5); ")
xs_out = val(src + "x = xs;", "x").ravel()
ps_out = val(src + "x = Ps;", "x").ravel()
assert np.allclose(xs_out, xs, atol=1e-10)
assert np.allclose(ps_out, Ps, atol=1e-10)
assert abs(float(val(src + "x = info.logLik;", "x")[0, 0]) - ll) < 1e-10
# Smoothed variance never exceeds filtered variance.
xf_out = val(src + "x = info.xFilt;", "x").ravel()
assert np.allclose(xf_out, xf, atol=1e-10)
assert np.all(ps_out <= np.array(Pf) + 1e-12)

# EM: log likelihood ascends monotonically and ends above start;
# Q, R stay positive.
src_em = ("y = [1; 1.2; 0.9; 1.4; 1.8; 2.1; 2.0; 2.4; 2.9; 3.1]; "
          "[xs, Ps, info] = kalmansmoother(y, 'Q', 0.1, 'R', 0.5, "
          "'EM', true); ")
trace = val(src_em + "x = info.logLikTrace;", "x").ravel()
assert len(trace) >= 2
assert np.all(np.diff(trace) >= -1e-8)
assert trace[-1] > trace[0]
assert float(val(src_em + "x = info.Q;", "x")[0, 0]) > 0
assert float(val(src_em + "x = info.R;", "x")[0, 0]) > 0
# EM on a longer simulated local-level series recovers the order
# of magnitude of the true Q=0.04, R=0.25.
src_sim = ("rng(11); T = 300; x = cumsum(0.2*randn(T,1)); "
           "y = x + 0.5*randn(T,1); "
           "[xs, Ps, info] = kalmansmoother(y, 'Q', 0.5, 'R', 0.5, "
           "'EM', true); ")
q_hat = float(val(src_sim + "x = info.Q;", "x")[0, 0])
r_hat = float(val(src_sim + "x = info.R;", "x")[0, 0])
assert 0.005 < q_hat < 0.3
assert 0.1 < r_hat < 0.6
expect_error("[xs, Ps] = kalmansmoother([1; 2], 'Q', 0.1);")
expect_error("[xs, Ps] = kalmansmoother([1; 2; 3], 'R', -1);")
expect_error("[xs, Ps] = kalmansmoother([1; 2; 3], 'ZZ', 1);")
print("phase 413 kalmansmoother: all tests passed")
