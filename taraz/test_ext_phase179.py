#!/usr/bin/env python3
"""Phase 179 tests: stepinfo / lsim / impulse (hand-computed)."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# 1/(s+1): step 1-exp(-t); rise ln(9)=2.1972, settling -ln(.02)=3.912
s = val("s = stepinfo(tf(1, [1 1]));", "s").data[0][0]
assert abs(s["SteadyState"][0, 0] - 1) < 1e-12, s
assert abs(s["RiseTime"][0, 0] - np.log(9)) < 0.01, s
assert abs(s["SettlingTime"][0, 0] - (-np.log(0.02))) < 0.02, s
assert s["Overshoot"][0, 0] == 0, s
# underdamped 1/(s^2+0.4s+1): zeta=0.2, overshoot exp(-pi*z/sqrt(1-z^2))
s2 = val("s = stepinfo(tf(1, [1 0.4 1]));", "s").data[0][0]
want_os = np.exp(-np.pi * 0.2 / np.sqrt(1 - 0.04)) * 100
assert abs(s2["Overshoot"][0, 0] - want_os) < 1.0, (s2, want_os)
# stepinfo(y,t) synthetic: 10% at t=0.2, 90% at t=1.8 -> rise 1.6
s3 = val("s = stepinfo([0 0.5 1 1], [0 1 2 3]);", "s").data[0][0]
assert abs(s3["RiseTime"][0, 0] - 1.6) < 1e-9, s3
assert s3["Peak"][0, 0] == 1 and s3["SteadyState"][0, 0] == 1
# lsim with unit input equals step response 1-exp(-t)
y = val("[y, t] = lsim(tf(1, [1 1]), ones(1, 5), 0:4);", "y")
assert np.allclose(y.ravel(), 1 - np.exp(-np.arange(5)),
                   atol=1e-10), y
# lsim ramp-ish: zero input stays zero; (num,den) form works
y0 = val("[y, t] = lsim(1, [1 1], zeros(1, 3), 0:2);", "y")
assert np.allclose(y0, 0), y0
# impulse of 1/(s+1) is exp(-t)
yi = val("[y, t] = impulse(tf(1, [1 1]), 0:0.5:2);", "y")
assert np.allclose(yi.ravel(), np.exp(-np.arange(0, 2.5, 0.5)),
                   atol=1e-10), yi
# errors
expect_error("[y, t] = lsim(tf(1, [1 1]), ones(1, 3), 0:4);")
expect_error("[y, t] = impulse(tf([1 1], [1 1]));")
expect_error("s = stepinfo([0 1], [0 1 2]);")
print("phase179 ok")
