#!/usr/bin/env python3
"""Phase 702 tests: objecttrack. Exact constant-velocity motion."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Object A: (f, 2f), velocity (1,2).  Object B: (20-f, 0), velocity
# (-1,0).  Noise-free detections: the Kalman state must converge to
# the exact motion and keep two identities for all 10 frames.
src = ("det = [(1:10)', (1:10)', 2*(1:10)'; "
       "(1:10)', 20-(1:10)', zeros(10,1)]; "
       "[tr, info] = objecttrack(det); ")
assert num(src + "x = info.trackCount;") == 2
assert num(src + "x = size(tr, 1);") == 20
assert num(src + "x = info.detectionCount;") == 20
# Last-frame rows: A at (10,20) with v=(1,2), B at (10,0) v=(-1,0).
last = val(src + "x = tr(19:20, :);", "x")
rows = sorted(last.tolist(), key=lambda r: -r[3])
assert abs(rows[0][2] - 10) < 0.05 and abs(rows[0][3] - 20) < 0.05
assert abs(rows[0][4] - 1) < 0.05 and abs(rows[0][5] - 2) < 0.05
assert abs(rows[1][2] - 10) < 0.05 and abs(rows[1][3]) < 0.05
assert abs(rows[1][4] + 1) < 0.05 and abs(rows[1][5]) < 0.05
# A gap of two missing frames is bridged by prediction (MaxAge 3):
# one identity survives frames 1..3 and 6..8.
src2 = ("det = [1 0 0; 2 1 0; 3 2 0; 6 5 0; 7 6 0; 8 7 0]; "
        "[tr, info] = objecttrack(det); ")
assert num(src2 + "x = info.trackCount;") == 1
assert num(src2 + "x = tr(end, 3);") > 6.5
expect_error("objecttrack([1 2]);")
expect_error("objecttrack([0 1 2; 1 2 3]);")
expect_error("objecttrack([1 0 0], 'Gate', -1);")
print("phase 702 objecttrack: all tests passed")
