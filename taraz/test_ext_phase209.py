#!/usr/bin/env python3
"""Phase 209 tests: polyroots/polyfromroots/polycompanion."""
import numpy as np

from mr import EvalError, run_source


def val(src, var):
    return run_source(src).env[var]


# x^2 - 3x + 2 = (x-1)(x-2), sorted descending.
src = "[r, mult] = polyroots([1 -3 2]);"
assert np.allclose(val(src, "r").ravel(), [2, 1], atol=1e-12)
assert np.allclose(val(src, "mult").ravel(), [1, 1])
# Leading zeros are trimmed.
r = val("r = polyroots([0 0 1 -3 2]);", "r")
assert np.allclose(r.ravel(), [2, 1], atol=1e-12)
# Double root (x-1)^2 = x^2 - 2x + 1 is clustered with multiplicity 2.
src = "[r, mult] = polyroots([1 -2 1]);"
assert np.allclose(val(src, "r").ravel(), [1], atol=1e-6)
assert np.allclose(val(src, "mult").ravel(), [2])
# x^2 + 1 has roots +i, -i (imaginary part descending).
r = val("r = polyroots([1 0 1]);", "r")
assert np.allclose(r.ravel(), [1j, -1j], atol=1e-12)
# Constant polynomial: no roots.
r = val("r = polyroots([5]);", "r")
assert r.shape == (0, 1)
# Cubic (x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x - 6.
r = val("r = polyroots([1 -6 11 -6]);", "r")
assert np.allclose(r.ravel(), [3, 2, 1], atol=1e-9)

# Coefficients from roots.
assert np.allclose(val("c = polyfromroots([1 2]);", "c"), [[1, -3, 2]])
c = val("c = polyfromroots([1i -1i]);", "c")
assert np.allclose(c, [[1, 0, 1]]) and not np.iscomplexobj(c)
assert np.allclose(val("c = polyfromroots([]);", "c"), [[1]])
# Round trip through a cubic.
c = val("c = polyfromroots(polyroots([1 -6 11 -6]));", "c")
assert np.allclose(c, [[1, -6, 11, -6]], atol=1e-8)

# Companion matrix of x^2 - 3x + 2.
comp = val("C = polycompanion([1 -3 2]);", "C")
assert np.allclose(comp, [[3, -2], [1, 0]])

for bad in ("polyroots([0 0 0]);", "polyroots([1 nan 1]);",
            "polycompanion([5]);", "polyfromroots([1 inf]);"):
    try:
        run_source(bad)
        raise AssertionError(f"expected EvalError: {bad}")
    except EvalError:
        pass

print("test_ext_phase209: all passed")
