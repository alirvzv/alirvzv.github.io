#!/usr/bin/env python3
"""Phase 302 tests: ellip, ellipord, cheb1ord."""
import math

import numpy as np
from scipy import signal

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

# ellip coefficients match scipy exactly.
b_ref, a_ref = signal.ellip(4, 1, 40, 0.5)
got_b = val("[b, a] = ellip(4, 1, 40, 0.5); x = b;")
got_a = val("[b, a] = ellip(4, 1, 40, 0.5); x = a;")
assert np.allclose(got_b.ravel(), b_ref, atol=1e-14)
assert np.allclose(got_a.ravel(), a_ref, atol=1e-14)
# Spec: passband ripple <= 1 dB, at Wn gain = -1 dB, stopband
# beyond 0.7 at most -40 dB (equiripple stopband).
w = np.linspace(0, math.pi, 4001)
_, h = signal.freqz(b_ref, a_ref, worN=w)
magdb = 20 * np.log10(np.maximum(np.abs(h), 1e-300))
assert magdb[w <= 0.5 * math.pi].min() >= -1.01
assert magdb[w >= 0.66 * math.pi].max() <= -39.9
_, hw = signal.freqz(b_ref, a_ref, worN=[0.5 * math.pi])
assert abs(20 * math.log10(abs(hw[0])) + 1) < 0.01
# zpk output: poles inside unit circle, zeros on it.
z = val("[z, p, k] = ellip(4, 1, 40, 0.5); x = z;")
p = val("[z, p, k] = ellip(4, 1, 40, 0.5); x = p;")
assert np.all(np.abs(p) < 1)
assert np.allclose(np.abs(z), 1, atol=1e-8)
# Analog highpass: DC gain ~ 0 (stopband), high-freq gain ~ 1.
b_h, a_h = signal.ellip(3, 1, 40, 10, btype="highpass",
                        analog=True)
assert abs(np.polyval(b_h, 0) / np.polyval(a_h, 0)) < 0.01
got = val("[b, a] = ellip(3, 1, 40, 10, 'high', 's'); x = b;")
assert np.allclose(got.ravel(), b_h, atol=1e-12)

# Order estimators vs scipy; elliptic needs fewer than
# Chebyshev, which needs fewer than Butterworth (phase 301: 8).
n_e, wn_e = signal.ellipord(0.4, 0.6, 3, 40)
n_c, wn_c = signal.cheb1ord(0.4, 0.6, 3, 40)
assert num("[n, Wn] = ellipord(0.4, 0.6, 3, 40); x = n;") == n_e
assert abs(num("[n, Wn] = ellipord(0.4, 0.6, 3, 40); x = Wn;")
           - wn_e) < 1e-12
assert num("[n, Wn] = cheb1ord(0.4, 0.6, 3, 40); x = n;") == n_c
assert n_e < n_c < 8
# Designed elliptic meets the spec it was ordered for.
b2, a2 = signal.ellip(n_e, 3, 40, wn_e)
_, h2 = signal.freqz(b2, a2, worN=[0.4 * math.pi, 0.6 * math.pi])
assert 20 * math.log10(abs(h2[0])) >= -3.01
assert 20 * math.log10(abs(h2[1])) <= -39.9

expect_error("[b, a] = ellip(4, 40, 1, 0.5);")
expect_error("[b, a] = ellip(0, 1, 40, 0.5);")
expect_error("[b, a] = ellip(4, 1, 40, 1.5);")
expect_error("[n, Wn] = ellipord(0.4, 0.6, 3, 3);")
expect_error("[n, Wn] = cheb1ord([0.3 0.6], 0.7, 3, 40);")
print("phase 302 ellip: all tests passed")
