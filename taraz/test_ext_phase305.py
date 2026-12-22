#!/usr/bin/env python3
"""Phase 305 tests: pyulear, lpc, levinson."""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# levinson exact: r = [1, 0.5] -> a = [1, -0.5], e = 0.75,
# k = -0.5 (AR(1) with pole 0.5: r1/r0 = 0.5, e = 1 - 0.25).
src = "[a, e, k] = levinson([1 0.5], 1); x = [a e k];"
assert np.allclose(val(src), [[1, -0.5, 0.75, -0.5]])
# levinson order 2 vs direct Toeplitz solve.
r = np.array([2.0, 1.0, 0.25])
R = np.array([[r[0], r[1]], [r[1], r[0]]])
a_ref = np.concatenate([[1], np.linalg.solve(R, -r[1:])])
e_ref = r[0] + a_ref[1:] @ r[1:]
got = val("[a, e, k] = levinson([2 1 0.25], 2); x = [a e];")
assert np.allclose(got.ravel(), np.append(a_ref, e_ref),
                   atol=1e-12)
# lpc on geometric decay: biased autocorr r0 = sum x^2,
# r1 = 0.5*(r0 - x_last^2)... hand formula a1 = -r1/r0.
x = 0.5 ** np.arange(10)
r0 = np.sum(x ** 2)
r1 = np.sum(x[:-1] * x[1:]) / 10 * 10 / 10  # biased: /N both
r1b = np.dot(x[:-1], x[1:]) / len(x)
r0b = r0 / len(x)
got = val("[a, e] = lpc(0.5.^(0:9), 1); x = [a e];")
assert np.allclose(got.ravel(),
                   [1, -r1b / r0b, r0b * (1 - (r1b / r0b) ** 2)],
                   atol=1e-12)
# pyulear: tone at 10 Hz, fs=256 -> peak at 10 Hz.
src = ("t = 0:255; x0 = sin(2*pi*10*t/256); "
       "[pxx, f] = pyulear(x0, 8, 512, 256); "
       "i = find(pxx == max(pxx)); x = f(i(1));")
assert abs(num(src) - 10.0) < 0.6
# pyulear integral (one-sided, df spacing) approximates the
# signal variance for a broadband AR(1) realization.
rng = np.random.default_rng(3)
e = rng.standard_normal(4000)
sig = np.zeros(4000)
for i in range(1, 4000):
    sig[i] = 0.8 * sig[i - 1] + e[i]
sig_lit = "[" + " ".join(f"{v:.10g}" for v in sig) + "]"
src = (f"[pxx, f] = pyulear({sig_lit}, 1, 1024, 100); "
       "x = sum(pxx) * (f(2) - f(1));")
integral = num(src)
assert abs(integral / np.var(sig) - 1) < 0.15
# AR(1) coefficient recovered: lpc pole near 0.8.
src = f"[a, e] = lpc({sig_lit}, 1); x = -a(2);"
assert abs(num(src) - 0.8) < 0.05

expect_error("[a, e, k] = levinson([1 2], 1);")
expect_error("[a, e] = lpc(ones(1, 10), 2);")
expect_error("[pxx, f] = pyulear([1 2 3], 3);")
expect_error("[pxx, f] = pyulear(sin(0:99), 0);")
print("phase 305 pyulear/lpc/levinson: all tests passed")
