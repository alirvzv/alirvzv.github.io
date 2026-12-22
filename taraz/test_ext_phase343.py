#!/usr/bin/env python3
"""Phase 343 tests: edge (canny/sobel/prewitt/roberts/log)."""
import numpy as np

from mr import run_source, EvalError


def val(src, var="BW"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


n = 0
# Vertical step: left 0 (cols1-4), right 100 (cols5-8), 8 rows.
step = "[zeros(8,4) 100*ones(8,4)]"
# Sobel explicit threshold: edge columns are 4 and 5 (1-based),
# i.e. indices 3,4, all rows (replicate padding).
BW = val(f"BW = edge({step}, 'sobel', 0.5);")
cols = np.where(BW.any(axis=0))[0].tolist()
assert cols == [3, 4]; n += 1
assert BW.all(axis=0)[3] and BW.all(axis=0)[4]; n += 1
# Prewitt same columns; Roberts marks column 4 only (2x2 kernel
# sits on the boundary pair).
BW = val(f"BW = edge({step}, 'prewitt', 0.5);")
assert np.where(BW.any(axis=0))[0].tolist() == [3, 4]; n += 1
BW = val(f"BW = edge({step}, 'roberts', 0.5);")
assert np.where(BW.any(axis=0))[0].tolist() == [3]; n += 1
# Canny: thin single-column edge at the step (col 4 or 5), rows
# 2..7 (borders suppressed), nothing elsewhere.
BW = val(f"BW = edge({step}, 'canny');")
cols = np.where(BW.any(axis=0))[0].tolist()
assert len(cols) == 1 and cols[0] in (3, 4); n += 1
rows = np.where(BW.any(axis=1))[0].tolist()
assert rows == [1, 2, 3, 4, 5, 6]; n += 1
assert BW.sum() == 6; n += 1
# Canny returned thresholds are the defaults [0.04 0.10].
src = f"[BW, th] = edge({step}, 'canny'); "
assert np.allclose(val(src, "th"), [[0.04, 0.10]]); n += 1
# Constant image: no edges, any method.
for m in ("sobel", "canny", "log"):
    BW = val(f"BW = edge(50*ones(6, 6), '{m}');")
    assert not BW.any(); n += 1
# Horizontal step with canny: single row edge.
hstep = "[zeros(4,8); 100*ones(4,8)]"
BW = val(f"BW = edge({hstep}, 'canny');")
rows = np.where(BW.any(axis=1))[0].tolist()
assert len(rows) == 1 and rows[0] in (3, 4); n += 1
# LoG zero crossing near the step column.
BW = val(f"BW = edge({step}, 'log', 0.1, 1.5);")
cols = np.where(BW.any(axis=0))[0].tolist()
assert cols and all(c in (2, 3, 4, 5) for c in cols); n += 1
# High threshold kills a weak edge next to a strong one:
# left step 0->10 at col4, right step 10->110 at col8.
two = "[zeros(8,3) 10*ones(8,4) 110*ones(8,3)]"
BW = val(f"BW = edge({two}, 'sobel', 0.5);")
cols = np.where(BW.any(axis=0))[0].tolist()
assert all(c >= 5 for c in cols) and cols; n += 1
BW = val(f"BW = edge({two}, 'sobel', 0.05);")
cols = np.where(BW.any(axis=0))[0].tolist()
assert any(c <= 3 for c in cols); n += 1
expect_error(f"BW = edge({step}, 'kirsch');"); n += 1
expect_error(f"BW = edge({step}, 'canny', [0.5 0.2]);"); n += 1
expect_error(f"BW = edge({step}, 'sobel', 2);"); n += 1
print(f"phase 343 edge/canny: {n} tests passed")
