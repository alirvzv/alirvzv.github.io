#!/usr/bin/env python3
"""Phase 779 tests: capm + apt.

Exact constructions: asset excess return = 0.001 + 1.5 * market
excess (beta 1.5, alpha 0.001, R^2 1) and a two-factor APT asset
with loadings [0.8, -0.4]; a noisy asset checked against the
covariance/variance beta definition computed here.
"""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(5)
market = rng.normal(0.008, 0.04, 60)
rf = 0.002
asset_exact = rf + 0.001 + 1.5 * (market - rf)
asset_noisy = rf - 0.0005 + 0.7 * (market - rf) \
    + rng.normal(0, 0.01, 60)
assets = np.column_stack([asset_exact, asset_noisy])
a_src = "[" + "; ".join(
    f"{r[0]!r} {r[1]!r}" for r in assets) + "]"
m_src = "[" + "; ".join(repr(float(v)) for v in market) + "]"
env = run_source(
    f"[beta, info] = capm({a_src}, {m_src}, {rf});").env
beta = [float(v) for v in env["beta"][0]]
info = env["info"].data[0][0]
assert abs(beta[0] - 1.5) < 1e-12
assert abs(float(info["alpha"][0, 0]) - 0.001) < 1e-12
assert abs(float(info["rSquared"][0, 0]) - 1.0) < 1e-12
assert float(info["residualVol"][0, 0]) < 1e-12
assert abs(float(info["correlation"][0, 0]) - 1.0) < 1e-12
# Noisy beta equals Cov/Var by definition.
beta_def = np.cov(asset_noisy - rf, market - rf)[0, 1] \
    / np.var(market - rf, ddof=1)
assert abs(beta[1] - beta_def) < 1e-12
assert 0.0 < float(info["rSquared"][0, 1]) < 1.0
# Expected return identity.
premium = float(info["marketPremium"][0, 0])
assert abs(premium - (market - rf).mean()) < 1e-15
exp_ret = [float(v) for v in info["expectedReturn"][0]]
assert abs(exp_ret[0] - (rf + 1.5 * premium)) < 1e-12

# APT exact two-factor asset plus a second asset.
f1 = rng.normal(0.006, 0.03, 80)
f2 = rng.normal(0.002, 0.02, 80)
factors = np.column_stack([f1, f2])
apt_asset = rf + 0.0008 + 0.8 * (f1 - rf) - 0.4 * (f2 - rf)
apt_asset2 = rf + 0.0 + 1.1 * (f1 - rf) + 0.3 * (f2 - rf)
apt_assets = np.column_stack([apt_asset, apt_asset2])
aa_src = "[" + "; ".join(
    f"{r[0]!r} {r[1]!r}" for r in apt_assets) + "]"
f_src = "[" + "; ".join(
    f"{r[0]!r} {r[1]!r}" for r in factors) + "]"
env = run_source(
    f"[beta, info] = apt({aa_src}, {f_src}, {rf});").env
beta = np.asarray(env["beta"], dtype=float)
info = env["info"].data[0][0]
assert beta.shape == (2, 2)
assert abs(beta[0, 0] - 0.8) < 1e-12
assert abs(beta[1, 0] + 0.4) < 1e-12
assert abs(beta[0, 1] - 1.1) < 1e-12
assert abs(beta[1, 1] - 0.3) < 1e-12
assert abs(float(info["alpha"][0, 0]) - 0.0008) < 1e-12
premia = [float(v) for v in info["factorPremia"][0]]
assert abs(premia[0] - (f1 - rf).mean()) < 1e-15
exp_ret = [float(v) for v in info["expectedReturn"][0]]
assert abs(exp_ret[0]
           - (rf + 0.8 * premia[0] - 0.4 * premia[1])) < 1e-12
assert abs(float(info["rSquared"][0, 0]) - 1.0) < 1e-12
expect_error("[beta, info] = capm([0.01; 0.02], [0.01; 0.02; 0.03]);")
expect_error("[beta, info] = capm([0.01; 0.02; 0.03],"
             " [0.01; 0.01; 0.01]);")
expect_error("[beta, info] = apt([0.01; 0.02; 0.03],"
             " [0.01 0.02; 0.02 0.01; 0.03 0.03]);")
print("phase 779 capm+apt: all tests passed")
