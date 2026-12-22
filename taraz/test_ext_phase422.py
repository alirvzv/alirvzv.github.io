#!/usr/bin/env python3
"""Phase 422 tests: dcc.

Seeded bivariate DCC-GARCH with known a/b and mean correlation:
recovery, correlation path inside (-1, 1) with unit diagonal,
forecast decaying toward the unconditional correlation,
three-asset run, error paths.
"""
import numpy as np

from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def lit(Y):
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    return "[" + "; ".join(" ".join(repr(float(v)) for v in row)
                           for row in Y) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(23)
n = 2000
a_t, b_t = 0.05, 0.90
Qbar = np.array([[1.0, 0.5], [0.5, 1.0]])
Q = Qbar.copy()
s2 = np.array([1.0, 1.0])
R = np.empty((n, 2))
corr_true = np.empty(n)
for t in range(n):
    d = np.sqrt(np.diag(Q))
    Rc = Q / np.outer(d, d)
    corr_true[t] = Rc[0, 1]
    u = np.linalg.cholesky(Rc) @ rng.normal(size=2)
    R[t] = np.sqrt(s2) * u
    Q = (1 - a_t - b_t) * Qbar + a_t * np.outer(u, u) + b_t * Q
    s2 = 0.05 + 0.10 * R[t] ** 2 + 0.85 * s2
r = env(f"[params, loglik, info] = dcc({lit(R)}, 'Horizon', 40);")
a_h, b_h = r["params"].ravel()
assert 0 < a_h < 0.2 and 0.5 < b_h < 0.999, r["params"]
assert abs(a_h + b_h - (a_t + b_t)) < 0.12, r["params"]
info = r["info"].data[0][0]
corr = info["corr"]
assert corr.shape == (n, 2, 2)
assert np.allclose(np.diagonal(corr, axis1=1, axis2=2), 1.0)
rho = corr[:, 0, 1]
assert np.all(np.abs(rho) < 1)
assert abs(rho.mean() - 0.5) < 0.1, rho.mean()
assert np.corrcoef(rho, corr_true)[0, 1] > 0.5
uncond = info["unconditionalCorr"][0, 1]
assert abs(uncond - 0.5) < 0.1
fc = info["forecastCorr"][:, 0, 1]
assert abs(fc[-1] - uncond) < abs(fc[0] - uncond) + 1e-9
assert np.all(info["sigma"] > 0)
assert np.allclose(np.var(info["stdResiduals"], axis=0), 1,
                   atol=0.15)
# Three assets run and stay valid.
R3 = np.column_stack([R, 0.5 * R[:, 0] + rng.normal(size=n)])
r3 = env(f"[params, loglik, info] = dcc({lit(R3)});")
c3 = info3 = r3["info"].data[0][0]["corr"]
assert c3.shape == (n, 3, 3)
assert np.all(np.abs(c3) <= 1.0 + 1e-9)
expect_error(f"dcc({lit(R[:, :1])});")
expect_error(f"dcc({lit(R[:50])});")
expect_error("dcc('abc');")
print("phase 422 dcc: all tests passed")
