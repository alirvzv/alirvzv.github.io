#!/usr/bin/env python3
"""Phase 218 tests: butter2, cheby1, freqz2."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# First-order Butterworth, Wn=0.5 (cutoff pi/2): the bilinear
# transform of 1/(s+1) prewarped at pi/2 is (1+z^-1)/2, i.e.
# b=[1/2 1/2], a=[1 0], with |H(e^{j pi/2})| = 1/sqrt(2).
it = run_source("[b, a] = butter2(1, 0.5);")
assert np.allclose(it.env["b"], [[0.5, 0.5]])
assert np.allclose(it.env["a"], [[1, 0]])

# Butterworth: DC gain 1, -3 dB at Wn, poles inside unit circle.
it = run_source("[b, a] = butter2(4, 0.5); "
                "[h, w, magdb] = freqz2(b, a, [0; 0.5*pi; pi]); "
                "[z, p, k] = butter2(4, 0.5);")
assert abs(it.env["h"][0, 0] - 1) < 1e-12
assert abs(it.env["magdb"][1, 0] - (-10 * np.log10(2))) < 1e-9
assert abs(it.env["h"][2, 0]) < 1e-12
assert np.all(np.abs(it.env["p"]) < 1)

# Analog Butterworth order 2, Wn=1: 1/(s^2+sqrt(2)s+1).
it = run_source("[b, a] = butter2(2, 1, 's');")
assert np.allclose(it.env["b"], [[0, 0, 1]])
assert np.allclose(it.env["a"], [[1, np.sqrt(2), 1]])

# Highpass kills DC, passes Nyquist with gain 1.
it = run_source("[b, a] = butter2(2, 0.5, 'high'); "
                "[h, w] = freqz2(b, a, [0; pi]);")
assert abs(it.env["h"][0, 0]) < 1e-12
assert abs(abs(it.env["h"][1, 0]) - 1) < 1e-9

# Bandpass: peak near band centre, small at DC.
it = run_source("[b, a] = butter2(2, [0.2 0.6]); "
                "[h, w, magdb] = freqz2(b, a, 512);")
assert it.env["magdb"][0, 0] < -20
assert np.max(it.env["magdb"]) > -0.1

# Chebyshev I: gain at Wn is exactly -Rp dB; even order DC gain
# is 10^(-Rp/20), odd order DC gain is 1.
it = run_source("[b, a] = cheby1(4, 1, 0.5); "
                "[h, w, magdb] = freqz2(b, a, [0; 0.5*pi]);")
assert abs(it.env["magdb"][1, 0] - (-1)) < 1e-9
assert abs(abs(it.env["h"][0, 0]) - 10 ** (-1 / 20)) < 1e-9
it = run_source("[b, a] = cheby1(3, 0.5, 0.5); "
                "dc = sum(b) / sum(a);")
assert abs(abs(it.env["dc"][0, 0]) - 1) < 1e-9

# freqz2 of the 2-point moving average by hand:
# H(e^{jw}) = (1+e^{-jw})/2; at w=pi/2: |H|=1/sqrt(2), phase=-pi/4.
it = run_source("[h, w, magdb, phase] = freqz2([1 1]/2, 1, "
                "[0; pi/2; pi]);")
assert np.allclose(it.env["h"].ravel(),
                   [1, 0.5 - 0.5j, 0], atol=1e-12)
assert abs(it.env["magdb"][1, 0] - (-10 * np.log10(2))) < 1e-12
assert abs(it.env["phase"][1, 0] - (-np.pi / 4)) < 1e-12

# freqz2 with fs: w output in Hz, n points up to fs/2.
it = run_source("[h, f] = freqz2(1, 1, 4, 100);")
assert np.allclose(it.env["f"].ravel(), [0, 12.5, 25, 37.5])
assert np.allclose(it.env["h"].ravel(), 1)

expect_error("[b, a] = butter2(2, 1.5);")        # Wn >= 1 digital
expect_error("[b, a] = butter2(2, 0.5, 'bandpass');")
expect_error("[b, a] = cheby1(2, -1, 0.5);")     # Rp <= 0
expect_error("[h, w] = freqz2([1 1], [0 1]);")   # a(1) = 0
expect_error("[b, a] = butter2(0, 0.5);")

print("phase 218: all tests passed")
