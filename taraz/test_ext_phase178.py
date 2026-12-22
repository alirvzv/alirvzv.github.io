#!/usr/bin/env python3
"""Phase 178 tests: fspecial / imgradient / otsuthresh."""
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


# average 3x3: every entry 1/9, sums to 1
h = val("h = fspecial('average', 3);", "h")
assert np.allclose(h, np.ones((3, 3)) / 9), h
# sobel exact kernel
hs = val("h = fspecial('sobel');", "h")
assert np.allclose(hs, [[1, 2, 1], [0, 0, 0], [-1, -2, -1]]), hs
# gaussian sums to 1 and centre is the max
hg = val("h = fspecial('gaussian', 5, 1);", "h")
assert abs(hg.sum() - 1) < 1e-12 and hg[2, 2] == hg.max(), hg
# laplacian alpha=0: [0 1 0; 1 -4 1; 0 1 0]
hl = val("h = fspecial('laplacian', 0);", "h")
assert np.allclose(hl, [[0, 1, 0], [1, -4, 1], [0, 1, 0]]), hl
# vertical edge: centre gradient magnitude = 4*10=40 (sobel), dir 0
src = "[G, D] = imgradient([0 0 10; 0 0 10; 0 0 10]);"
G = val(src, "G")
D = val(src, "D")
assert abs(G[1, 1] - 40) < 1e-12, G
assert abs(D[1, 1]) < 1e-12, D
# downward-increasing: direction -90 at centre
src2 = "[G, D] = imgradient([0 0 0; 0 0 0; 10 10 10]);"
assert abs(val(src2, "D")[1, 1] + 90) < 1e-9, val(src2, "D")
# flat image: zero magnitude
Gf = val("[G, D] = imgradient(ones(4));", "G")
assert np.allclose(Gf, 0), Gf
# otsu on two spikes [10 0 0 10]: any split between classes is
# optimal; first maximiser is index 0 -> level 0, effectiveness 1
lv = val("[l, e] = otsuthresh([10 0 0 10]);", "l")
ef = val("[l, e] = otsuthresh([10 0 0 10]);", "e")
assert lv[0, 0] == 0 and abs(ef[0, 0] - 1) < 1e-12, (lv, ef)
# counts [5 5 0 0 5 5]: split after bin1 (level 1/5=0.2) separates
lv2 = val("l = otsuthresh([5 5 0 0 5 5]);", "l")
assert abs(lv2[0, 0] - 0.2) < 1e-12, lv2
# errors
expect_error("h = fspecial('bogus');")
expect_error("h = fspecial('gaussian', 5, -1);")
expect_error("[G, D] = imgradient([1 2; 3 4], 'roberts');")
expect_error("l = otsuthresh([0 0 0]);")
print("phase178 ok")
