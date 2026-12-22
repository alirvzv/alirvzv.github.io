#!/usr/bin/env python3
"""Phase 429 tests: waveletdenoise.

Exact reconstruction with 'Threshold', 'none' for every wavelet
(including an odd length), denoising MSE improvement on a
seeded sine-plus-noise signal, Bayes/SURE variants, hard mode,
sigma estimate near the true noise level, error paths.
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


rng = np.random.default_rng(59)
x = rng.normal(size=255)                     # odd length
for w in ("haar", "db2", "db4", "sym4"):
    r = env(f"[xd, info] = waveletdenoise({lit(x)}, 'Wavelet', "
            f"'{w}', 'Threshold', 'none', 'Level', 4);")
    assert np.allclose(r["xd"].ravel(), x, atol=1e-10), w
# Denoising: smooth signal + noise.
n = 512
t = np.arange(1, n + 1, dtype=float)
clean = np.sin(2 * np.pi * t / 64) + 0.5 * np.sin(2 * np.pi * t / 17)
noisy = clean + rng.normal(scale=0.4, size=n)
r2 = env(f"[xd, info] = waveletdenoise({lit(noisy)});")
mse_in = np.mean((noisy - clean) ** 2)
mse_out = np.mean((r2["xd"].ravel() - clean) ** 2)
assert mse_out < 0.45 * mse_in, (mse_in, mse_out)
sigma = float(r2["info"].data[0][0]["sigma"][0, 0])
assert abs(sigma - 0.4) < 0.12, sigma
for kind in ("sure", "bayes"):
    rk = env(f"[xd, info] = waveletdenoise({lit(noisy)}, "
             f"'Threshold', '{kind}');")
    assert np.mean((rk["xd"].ravel() - clean) ** 2) < 0.6 * mse_in
rh = env(f"[xd, info] = waveletdenoise({lit(noisy)}, "
         f"'Mode', 'hard');")
assert np.mean((rh["xd"].ravel() - clean) ** 2) < 0.6 * mse_in
# Fixed huge threshold kills details: output is the smooth approx,
# far from the noisy input but with lower energy.
rf = env(f"[xd, info] = waveletdenoise({lit(noisy)}, "
         f"'Threshold', 100);")
assert float(rf["info"].data[0][0]["energyRatio"][0, 0]) < 0.9
# Constant signal passes through unchanged (details are zero).
rc = env(f"[xd, info] = waveletdenoise({lit(np.full(64, 3.0))});")
assert np.allclose(rc["xd"].ravel(), 3.0, atol=1e-10)
expect_error(f"waveletdenoise({lit(x[:4])});")
expect_error(f"waveletdenoise({lit(x)}, 'Wavelet', 'xx');")
expect_error(f"waveletdenoise({lit(x)}, 'Level', 99);")
expect_error(f"waveletdenoise({lit(x)}, 'Threshold', -1);")
expect_error("waveletdenoise('abc');")
print("phase 429 waveletdenoise: all tests passed")
