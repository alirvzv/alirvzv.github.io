#!/usr/bin/env python3
"""Phase 303 tests: invfreqz recovers known filters."""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Exact recovery: H = 1/(1 - 0.5 z^-1).
src = ("w = linspace(0, pi, 64); "
       "h = ones(1, 64) ./ (1 - 0.5*exp(-1i*w)); "
       "[b, a] = invfreqz(h, w, 0, 1); x = [b a];")
assert np.allclose(val(src), [[1, 1, -0.5]], atol=1e-10)
# Exact recovery: H = (0.2 + 0.3 z^-1)/(1 - 0.9 z^-1 + 0.2 z^-2)
# (poles 0.5, 0.4). Response built in closed form here.
w = np.linspace(0, np.pi, 128)
z1 = np.exp(-1j * w)
h = (0.2 + 0.3 * z1) / (1 - 0.9 * z1 + 0.2 * z1 ** 2)
h_lit = "[" + " ".join(f"{v.real:.17g}{v.imag:+.17g}i"
                       for v in h) + "]"
w_lit = "[" + " ".join(f"{v:.17g}" for v in w) + "]"
src = (f"[b, a] = invfreqz({h_lit}, {w_lit}, 1, 2); "
       "x = [b a];")
assert np.allclose(val(src), [[0.2, 0.3, 1, -0.9, 0.2]],
                   atol=1e-9)
# FIR fit (na=0): H = 1 + 0.5 z^-1 exactly.
src = ("w = linspace(0, pi, 32); h = 1 + 0.5*exp(-1i*w); "
       "[b, a] = invfreqz(h, w, 1, 0); x = [b a];")
assert np.allclose(val(src), [[1, 0.5, 1]], atol=1e-12)
# Weighted fit still recovers the exact filter.
src = ("w = linspace(0, pi, 64); "
       "h = ones(1, 64) ./ (1 - 0.5*exp(-1i*w)); "
       "[b, a] = invfreqz(h, w, 0, 1, ones(1, 64)); x = a;")
assert np.allclose(val(src), [[1, -0.5]], atol=1e-10)
# Approximate fit quality: first-order fit of a second-order
# lowpass must beat the trivial b=mean gain, a=[1 0] in output
# error over the grid (SK iteration, not just Levy).
h2 = 1.0 / (1 - 0.9 * z1 + 0.2 * z1 ** 2)
h2_lit = "[" + " ".join(f"{v.real:.17g}{v.imag:+.17g}i"
                        for v in h2) + "]"
src = f"[b, a] = invfreqz({h2_lit}, {w_lit}, 0, 1); x = [b a];"
ba = val(src).ravel()
fit = ba[0] / (1 + ba[2] * z1)
err_fit = np.max(np.abs(fit - h2))
err_triv = np.max(np.abs(np.mean(np.abs(h2)) - h2))
assert err_fit < 0.5 * err_triv

expect_error("[b, a] = invfreqz([1 1], [0 4], 0, 1);")
expect_error("[b, a] = invfreqz([1 1 1], [0 1], 0, 1);")
expect_error("[b, a] = invfreqz([1 1], [0 1], 1, 1);")
expect_error("[b, a] = invfreqz([1 1], [0 1], -1, 1);")
print("phase 303 invfreqz: all tests passed")
