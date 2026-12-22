#!/usr/bin/env python3
"""Phase 421 tests: egarch and tgarch.

Seeded simulations with known parameters: leverage sign and
magnitude recovery, log-likelihood at the estimate at least the
value at the truth (recomputed here), positive sigma, forecast
convergence toward the unconditional variance, error paths.
"""
import numpy as np

from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def lit(x):
    x = np.asarray(x, dtype=float).ravel()
    return "[" + "; ".join(repr(float(v)) for v in x) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# --- EGARCH DGP: omega=-0.1, alpha=0.15, gamma=-0.12, beta=0.95
rng = np.random.default_rng(17)
n = 3000
om, al, ga, be = -0.1, 0.15, -0.12, 0.95
lv = np.empty(n)
e = np.empty(n)
lv[0] = om / (1 - be)
z = rng.normal(size=n)
for t in range(n):
    e[t] = np.exp(0.5 * lv[t]) * z[t]
    if t + 1 < n:
        lv[t + 1] = (om + be * lv[t]
                     + al * (abs(z[t]) - np.sqrt(2 / np.pi))
                     + ga * z[t])
r = env(f"[params, loglik, info] = egarch({lit(e)}, 'Mean', 0, "
        f"'Horizon', 60);")
o_h, a_h, g_h, b_h = r["params"].ravel()
assert g_h < -0.04, r["params"]              # leverage recovered
assert abs(b_h - be) < 0.06, r["params"]
assert abs(a_h - al) < 0.1, r["params"]
info = r["info"].data[0][0]
assert np.all(info["sigma"] > 0)
assert abs(np.var(info["stdResiduals"]) - 1) < 0.15
fc = info["forecastVar"].ravel()
uncond = float(info["unconditionalVar"][0, 0])
assert abs(fc[-1] - uncond) / uncond < 0.35  # converging
# Log-likelihood beats the truth (same recursion, same start).
lv2 = np.empty(n)
lv2[0] = np.log(np.var(e))
for t in range(1, n):
    zt = e[t - 1] / np.exp(0.5 * lv2[t - 1])
    lv2[t] = (om + be * lv2[t - 1]
              + al * (abs(zt) - np.sqrt(2 / np.pi)) + ga * zt)
ll_true = -0.5 * np.sum(np.log(2 * np.pi) + lv2
                        + e ** 2 / np.exp(lv2))
assert float(r["loglik"][0, 0]) >= ll_true - 1e-6

# --- TGARCH DGP: omega=0.02, aPos=0.03, aNeg=0.14, beta=0.88
rng = np.random.default_rng(19)
om, ap, an, be = 0.02, 0.03, 0.14, 0.88
sig = np.empty(n)
e2 = np.empty(n)
persist = (ap + an) / 2 * np.sqrt(2 / np.pi) + be
sig[0] = om / (1 - persist)
z = rng.normal(size=n)
for t in range(n):
    e2[t] = sig[t] * z[t]
    if t + 1 < n:
        sig[t + 1] = (om + ap * max(e2[t], 0)
                      + an * max(-e2[t], 0) + be * sig[t])
r2 = env(f"[params, loglik, info] = tgarch({lit(e2)}, 'Mean', 0, "
         f"'Horizon', 60);")
o_h, ap_h, an_h, b_h = r2["params"].ravel()
assert an_h > ap_h + 0.03, r2["params"]      # asymmetry recovered
assert abs(b_h - be) < 0.08, r2["params"]
info2 = r2["info"].data[0][0]
assert np.all(info2["sigma"] > 0)
assert abs(np.var(info2["stdResiduals"]) - 1) < 0.15
fc2 = info2["forecastVar"].ravel()
uncond2 = float(info2["unconditionalVar"][0, 0])
assert abs(fc2[-1] - uncond2) / uncond2 < 0.35
expect_error(f"egarch({lit(e[:30])});")
expect_error(f"tgarch({lit(np.ones(100))});")
expect_error("egarch('abc');")
print("phase 421 egarch/tgarch: all tests passed")
