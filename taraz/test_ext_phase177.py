#!/usr/bin/env python3
"""Phase 177 tests: imresize / imrotate (hand-computed)."""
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


I = "[0 10; 20 30]"
# nearest 2x: each pixel becomes a 2x2 block
J = val(f"J = imresize({I}, 2, 'nearest');", "J")
assert np.allclose(J, [[0, 0, 10, 10], [0, 0, 10, 10],
                       [20, 20, 30, 30], [20, 20, 30, 30]]), J
# bilinear to 3x3: centre is the mean 15, corners clamped to pixels
J3 = val(f"J = imresize({I}, [3 3], 'bilinear');", "J")
assert abs(J3[1, 1] - 15) < 1e-12, J3
assert J3[0, 0] == 0 and J3[2, 2] == 30, J3
# identity scale
assert np.allclose(val(f"J = imresize({I}, 1);", "J"),
                   [[0, 10], [20, 30]])
# rotate 90 CCW: [[0 10],[20 30]] -> [[10 30],[0 20]]
R = val(f"J = imrotate({I}, 90, 'nearest');", "J")
assert np.allclose(R, [[10, 30], [0, 20]]), R
# rotate 180
R2 = val(f"J = imrotate({I}, 180, 'nearest', 'crop');", "J")
assert np.allclose(R2, [[30, 20], [10, 0]]), R2
# loose 45 degrees grows the canvas: 2x2 -> ceil(2*sqrt2)=3
R3 = val(f"J = imrotate({I}, 45, 'nearest'); s = size(J);", "s")
assert np.allclose(R3, [[3, 3]]), R3
# errors
expect_error(f"J = imresize({I}, 0);")
expect_error(f"J = imresize({I}, 2, 'cubic');")
expect_error(f"J = imrotate({I}, 30, 'bilinear', 'tight');")
expect_error("J = imresize([], 2);")
print("phase177 ok")
