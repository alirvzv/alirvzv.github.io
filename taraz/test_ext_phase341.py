#!/usr/bin/env python3
"""Phase 341 tests: bicubicresize / lanczosresize."""
import numpy as np

from mr import run_source, EvalError


def val(src, var="J"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


n = 0
# Constant image stays exactly constant at any scale, both kernels.
for fn in ("bicubicresize", "lanczosresize"):
    J = val(f"J = {fn}(5*ones(4, 6), 2.5);")
    assert J.shape == (10, 15) and np.allclose(J, 5); n += 1
    J = val(f"J = {fn}(5*ones(8, 8), 0.25);")
    assert J.shape == (2, 2) and np.allclose(J, 5); n += 1
    # Identity at scale 1.
    J = val(f"J = {fn}([0 10 20; 30 40 50], 1);")
    assert np.allclose(J, [[0, 10, 20], [30, 40, 50]], atol=1e-10)
    n += 1
# Bicubic reproduces a linear ramp exactly in the interior:
# row ramp 0,10,...,70 upscaled x2; output col 6 (index5) samples
# x = 5.5/2-0.5 = 2.25 -> 22.5; col 10 samples 4.25 -> 42.5.
J = val("J = bicubicresize([0 10 20 30 40 50 60 70], 2);")
assert J.shape == (2, 16) or J.shape == (1, 16); n += 1
row = J[0]
assert abs(row[5] - 22.5) < 1e-10; n += 1
assert abs(row[9] - 42.5) < 1e-10; n += 1
# Lanczos-3 is truncated, so it does not reproduce a ramp exactly:
# interior error here is about 0.2 on a slope of 10/pixel (2%).
J = val("J = lanczosresize([0 10 20 30 40 50 60 70], 2);")
assert abs(J[0, 5] - 22.5) < 0.25; n += 1
# Explicit output size.
J = val("J = bicubicresize(ones(4, 4), [7 3]);")
assert J.shape == (7, 3); n += 1
# Anti-aliasing: checkerboard 9x9 (0/100) downscaled to 3x3, so
# output centres land exactly on input pixels.  With AA each output
# averages its neighbourhood -> ~50; without AA it samples single
# pixels -> the checkerboard survives at full contrast (aliasing).
cb = "100*mod((1:9)' + (1:9), 2)"
Jaa = val(f"J = bicubicresize({cb}, [3 3]);")
assert np.all(np.abs(Jaa - 50) < 2); n += 1
Jno = val(f"J = bicubicresize({cb}, [3 3], 'Antialiasing', false);")
assert np.max(np.abs(Jno - 50)) > 40; n += 1
# Mean preservation on a smooth image downscaled with AA.
J = val("J = lanczosresize([0 20 40 60; 10 30 50 70; "
        "20 40 60 80; 30 50 70 90], [2 2]);")
assert abs(J.mean() - 45) < 1.0; n += 1
# Step edge overshoot: bicubic rings slightly (values outside
# [0,100]) next to a hard step, bilinear would not.
step = "[zeros(1,4) 100*ones(1,4)]"
J = val(f"J = bicubicresize({step}, [1 32]);")
assert J.min() < -1 and J.max() > 101; n += 1
expect_error("J = bicubicresize(ones(3), 0);"); n += 1
expect_error("J = lanczosresize(ones(3), [2.5 2]);"); n += 1
expect_error("J = bicubicresize('x', 2);"); n += 1
print(f"phase 341 bicubic/lanczos resize: {n} tests passed")
