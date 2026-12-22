#!/usr/bin/env python3
"""Phase 220 tests: xcorr and conv2."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Autocorrelation of [1 2 3] by hand: lags -2..2, c = [3 8 14 8 3].
it = run_source("[c, lags] = xcorr([1; 2; 3]);")
assert np.allclose(it.env["lags"].ravel(), [-2, -1, 0, 1, 2])
assert np.allclose(it.env["c"].ravel(), [3, 8, 14, 8, 3])

# x delayed by one sample relative to y: peak at lag +1.
it = run_source("[c, lags] = xcorr([0; 1; 0], [1; 0; 0]);")
assert it.env["lags"][np.argmax(it.env["c"]), 0] == 1
assert np.max(it.env["c"]) == 1

# Scaling options by hand.
it = run_source("[c, lags] = xcorr([1; 2; 3], 'biased');")
assert np.allclose(it.env["c"].ravel(),
                   np.array([3, 8, 14, 8, 3]) / 3)
it = run_source("[c, lags] = xcorr([1; 2; 3], 'unbiased');")
assert np.allclose(it.env["c"].ravel(), [3, 4, 14 / 3, 4, 3])
it = run_source("[c, lags] = xcorr([1; 2; 3], 1, 'coeff');")
assert np.allclose(it.env["lags"].ravel(), [-1, 0, 1])
assert np.allclose(it.env["c"].ravel(), [8 / 14, 1, 8 / 14])

# Row input gives row output; complex autocorrelation at lag 0
# is sum |x|^2.
it = run_source("[c, lags] = xcorr([1 2 3]);")
assert it.env["c"].shape == (1, 5)
it = run_source("[c, lags] = xcorr([1i; 2]);")
assert abs(it.env["c"][1, 0] - 5) < 1e-12

# conv2 full by hand: A padded minus A shifted by (1,1).
it = run_source("C = conv2([1 2; 3 4], [1 0; 0 -1]);")
assert np.allclose(it.env["C"],
                   [[1, 2, 0], [3, 3, -2], [0, -3, -4]])
it = run_source("C = conv2([1 2; 3 4], [1 0; 0 -1], 'same');")
assert np.allclose(it.env["C"], [[1, 2], [3, 3]])

# Valid convolution of ones with ones counts the overlap.
it = run_source("C = conv2(ones(3), ones(2), 'valid');")
assert np.allclose(it.env["C"], [[4, 4], [4, 4]])

# Identity kernel in 'same' mode returns A unchanged.
it = run_source("A = [1 2 3; 4 5 6; 7 8 9]; "
                "C = conv2(A, [0 0 0; 0 1 0; 0 0 0], 'same');")
assert np.allclose(it.env["C"], [[1, 2, 3], [4, 5, 6], [7, 8, 9]])

# Separable form equals the outer-product kernel form.
it = run_source("A = [1 2; 3 4]; "
                "C1 = conv2([1; 1], [1 1], A, 'valid'); "
                "C2 = conv2(A, ones(2), 'valid');")
assert np.allclose(it.env["C1"], [[10]])
assert np.allclose(it.env["C1"], it.env["C2"])

expect_error("[c, l] = xcorr([1; 2], 'normalized');")
expect_error("[c, l] = xcorr([1; 2], -1);")
expect_error("C = conv2([1 2], [1 2], 'middle');")
expect_error("C = conv2(ones(2), ones(3), 'valid');")

print("phase 220: all tests passed")
