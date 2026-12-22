#!/usr/bin/env python3
"""Phase 306 tests: xcov, hilbert, envelope."""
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

# xcov hand: x=[1 2 3 4], mean 2.5, d=[-1.5 -0.5 0.5 1.5].
# c(0)=5, c(1)= (-0.5)(-1.5)+(0.5)(-0.5)+(1.5)(0.5)=1.25,
# c(2)= (0.5)(-1.5)+(1.5)(-0.5)=-1.5, c(3)=(1.5)(-1.5)=-2.25.
c = val("[c, lags] = xcov([1 2 3 4]); x = c;").ravel()
assert np.allclose(c, [-2.25, -1.5, 1.25, 5, 1.25, -1.5, -2.25])
lags = val("[c, lags] = xcov([1 2 3 4]); x = lags;").ravel()
assert np.allclose(lags, np.arange(-3, 4))
# coeff: c(0)=1.
c = val("[c, lags] = xcov([1 2 3 4], 'coeff'); x = c(4);")
assert abs(float(c[0, 0]) - 1) < 1e-12
# biased divides by N=4; unbiased by overlap counts.
c = val("[c, lags] = xcov([1 2 3 4], 'biased'); x = c(4);")
assert abs(float(c[0, 0]) - 1.25) < 1e-12
c = val("[c, lags] = xcov([1 2 3 4], 1, 'unbiased'); x = c;")
assert np.allclose(c.ravel(), [1.25 / 3, 5 / 4, 1.25 / 3])
# Cross: y delayed x peaks at positive lag. x pulse train,
# y = x shifted right by 2 -> c(lag) max at lag=2? c(lag) =
# sum x(n+lag) y(n); y(n)=x(n-2) so peak when lag=2... check
# sign convention against direct definition in python.
rng = np.random.default_rng(1)
x = rng.standard_normal(50)
y = np.roll(x, 2)
xl = "[" + " ".join(f"{v:.17g}" for v in x) + "]"
yl = "[" + " ".join(f"{v:.17g}" for v in y) + "]"
c = val(f"[c, lags] = xcov({xl}, {yl}, 5); x = c;").ravel()
xd, yd = x - x.mean(), y - y.mean()
ref = np.array([sum(xd[k + lag] * yd[k]
                    for k in range(50)
                    if 0 <= k + lag < 50)
                for lag in range(-5, 6)])
assert np.allclose(c, ref, atol=1e-10)

# hilbert: cos -> exp(i*theta) (exact for full periods).
t = np.arange(64)
z = val("t = 0:63; x = hilbert(cos(2*pi*t/16));").ravel()
assert np.allclose(z, np.exp(1j * 2 * np.pi * t / 16),
                   atol=1e-12)
# envelope of AM: (1+0.5 cos slow) * cos fast -> 1+0.5 cos slow
# (interior, away from FFT edge effects).
src = ("t = 0:1023; x0 = (1 + 0.5*cos(2*pi*t/256)) .* "
       "cos(2*pi*t/16); e = envelope(x0); x = e(257:768);")
e = val(src).ravel()
ref = 1 + 0.5 * np.cos(2 * np.pi * np.arange(256, 768) / 256)
assert np.max(np.abs(e - ref)) < 0.02
# envelope of constant-amplitude tone is constant.
e = val("t = 0:63; x = envelope(2*cos(2*pi*t/16));").ravel()
assert np.allclose(e, 2.0, atol=1e-10)

expect_error("[c, lags] = xcov([1 1 1], 'coeff');")
expect_error("[c, lags] = xcov([1 2], 'bogus');")
expect_error("z = hilbert([1 2; 3 4]);")
print("phase 306 xcov/hilbert/envelope: all tests passed")
