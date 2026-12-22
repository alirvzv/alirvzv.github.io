#!/usr/bin/env python3
"""Phase 307 tests: upfirdn, decimate."""
import numpy as np
from scipy import signal

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# upfirdn hand: x=[1 2], p=2 -> [1 0 2 0], conv [1 1] ->
# [1 1 2 2 0], trimmed to ceil(((2-1)*2+2)/1) = 4 samples.
y = val("x = upfirdn([1 2], [1 1], 2, 1);").ravel()
assert np.allclose(y, [1, 1, 2, 2])
# p=1,q=2,h=[1]: every second sample.
y = val("x = upfirdn([1 2 3 4 5], 1, 1, 2);").ravel()
assert np.allclose(y, [1, 3, 5])
# Rational 3/2 vs scipy on a fixed signal.
rng = np.random.default_rng(5)
x = rng.standard_normal(40)
h = signal.firwin(31, 0.4)
xl = "[" + " ".join(f"{v:.17g}" for v in x) + "]"
hl = "[" + " ".join(f"{v:.17g}" for v in h) + "]"
y = val(f"x = upfirdn({xl}, {hl}, 3, 2);").ravel()
assert np.allclose(y, signal.upfirdn(h, x, up=3, down=2),
                   atol=1e-12)
# Column orientation preserved.
y = val("x = upfirdn([1; 2], [1 1], 2, 1);")
assert y.shape == (4, 1)

# decimate: slow tone survives (amplitude ~1, same phase:
# FIR zero-phase), length ceil(256/4)=64.
y = val("t = 0:255; x = decimate(sin(2*pi*t/64), 4);").ravel()
assert len(y) == 64
ref = np.sin(2 * np.pi * np.arange(64) / 16)
assert np.max(np.abs(y[8:-8] - ref[8:-8])) < 0.02
# Fast tone above new Nyquist is anti-aliased away, not folded:
# period 6 samples, decimate 4 -> new Nyquist period 8.
y = val("t = 0:1023; x = decimate(sin(2*pi*t/6), 4);").ravel()
assert np.max(np.abs(y[16:-16])) < 0.05
# DC passes unchanged in the interior (FIR edge transient
# at both ends is expected and bounded).
y = val("x = decimate(ones(1, 256), 4);").ravel()
assert np.allclose(y[8:-8], 1.0, atol=0.01)

expect_error("y = upfirdn([1 2], [1 1], 0, 1);")
expect_error("y = decimate([1 2 3], 4);")
expect_error("y = decimate(ones(1, 256), 4, 'bogus');")
print("phase 307 upfirdn/decimate: all tests passed")
