#!/usr/bin/env python3
"""Phase 418 tests: johansen.

Seeded cointegrated pair (rank 1, beta ratio near -1), seeded
independent random walks (rank 0), eigenvalue/trace identities
recomputed from the returned eigenvalues, beta/alpha/Pi
consistency, three-variable system with one relation, errors.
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


rng = np.random.default_rng(7)
n = 500
x = np.cumsum(rng.normal(size=n))
u = np.zeros(n)
e = rng.normal(size=n)
for t in range(1, n):
    u[t] = 0.5 * u[t - 1] + e[t]
Y = np.column_stack([x, x + u])
r = env(f"[rank, p, stat, info] = johansen({lit(Y)}, 'Lags', 2);")
assert float(r["rank"][0, 0]) == 1.0
info = r["info"].data[0][0]
lam = info["eigenvalues"].ravel()
assert np.all((lam >= 0) & (lam < 1)) and lam[0] > lam[1]
nobs = float(info["nobs"][0, 0])
# Trace identity from the eigenvalues alone.
for rr in range(2):
    expected = -nobs * np.sum(np.log(1 - lam[rr:]))
    assert abs(info["traceStat"].ravel()[rr] - expected) < 1e-8
    assert abs(info["maxEigStat"].ravel()[rr]
               + nobs * np.log(1 - lam[rr])) < 1e-8
beta = info["beta"].ravel()
assert abs(beta[0] - 1.0) < 1e-12
assert abs(beta[1] + 1.0) < 0.15, beta       # y2 - y1 stationary
alpha_m = info["alpha"].ravel()
# ECT = y1 - y2 = -u and dy2 contains du = -0.5u + e, so the
# loading on the ECT is positive and beta'alpha < 0 (stability).
assert alpha_m[1] > 0.1, alpha_m
assert beta @ alpha_m < 0
assert np.allclose(info["Pi"], np.outer(alpha_m, beta), atol=1e-10)
p = r["p"].ravel()
assert p[0] < 0.01 and p[1] > 0.05
# Independent random walks: rank 0.
rng2 = np.random.default_rng(21)
Y2 = np.cumsum(rng2.normal(size=(n, 2)), axis=0)
r2 = env(f"[rank, p] = johansen({lit(Y2)});")
assert float(r2["rank"][0, 0]) == 0.0, r2["p"]
# Three series, one cointegrating relation.
z = np.cumsum(rng.normal(size=n))
Y3 = np.column_stack([x, x + u, z])
r3 = env(f"[rank, p, stat, info] = johansen({lit(Y3)}, 'Lags', 2);")
assert float(r3["rank"][0, 0]) == 1.0, r3["p"]
assert r3["info"].data[0][0]["beta"].shape == (3, 1)
expect_error(f"johansen({lit(Y[:, :1])});")
expect_error(f"johansen({lit(np.cumsum(rng.normal(size=(100, 6)), axis=0))});")
expect_error(f"johansen({lit(Y[:20])});")
expect_error(f"johansen({lit(Y)}, 'Lags', 0);")
expect_error("johansen('abc');")
print("phase 418 johansen: all tests passed")
