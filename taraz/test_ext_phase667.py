#!/usr/bin/env python3
"""Phase 667 tests: scsrunoff. Hand-computed SCS values."""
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


# CN=80: S = 25400/80-254 = 63.5 mm, Ia = 12.7 mm.
# P=50 mm: Q = (50-12.7)^2/(50-12.7+63.5) = 13.8025 mm.
src = "[q, info] = scsrunoff(50, 80, 10, 2, 1); "
assert abs(num(src + "x = info.retentionMm;") - 63.5) < 1e-9
assert abs(num(src + "x = info.initialAbstractionMm;") - 12.7) < 1e-9
assert abs(num(src + "x = info.runoffDepthMm;") - 13.802480158730157) < 1e-9
assert abs(num(src + "x = info.runoffVolumeM3;") - 138024.80158730157) < 1e-6
assert abs(num(src + "x = info.runoffCoefficient;")
           - 13.802480158730157 / 50) < 1e-12
# Hydrograph volume equals runoff volume exactly (normalised UH).
q = val(src, "q")
assert abs(q.sum() * 3600 - 138024.80158730157) < 1e-6
# Peak near qp*Q with qp = 0.208*A/Tp, Tp = 0.5+0.6*2 = 1.7 h:
# 0.208*10/1.7*13.80 = 16.89 m3/s (discrete sampling within 25 %).
assert abs(num(src + "x = info.tpH;") - 1.7) < 1e-12
peak = num(src + "x = info.peakFlowM3s;")
assert 0.75 * 16.89 < peak < 1.25 * 16.89
assert abs(peak - q.max()) < 1e-12
# CN=100 is impervious: all rain runs off.
src = "[q, info] = scsrunoff([10 20 5], 100, 5, 1, 1); "
assert abs(num(src + "x = info.runoffDepthMm;") - 35) < 1e-9
ex = val(src + "x = info.excessMm;", "x")
assert ex.tolist() == [[10.0, 20.0, 5.0]]
# Rain below initial abstraction produces no runoff.
src = "[q, info] = scsrunoff([3 4 5], 80, 10, 2, 1); "
assert num(src + "x = info.runoffDepthMm;") == 0
assert num(src + "x = info.peakFlowM3s;") == 0
# Incremental excess sums to total runoff depth; Ia charged once, so
# splitting 50 mm into five 10 mm bursts gives the same depth.
src = "[q, info] = scsrunoff([10 10 10 10 10], 80, 10, 2, 1); "
assert abs(num(src + "x = info.runoffDepthMm;") - 13.802480158730157) < 1e-9
ex = val(src + "x = info.excessMm;", "x")
assert abs(ex.sum() - 13.802480158730157) < 1e-9
assert ex[0, 0] == 0 and ex[0, 1] > 0  # first burst inside Ia
# AMC III raises CN: 80/(0.427+0.00573*80) = 90.355; AMC I lowers it.
src = "[q, info] = scsrunoff(50, 80, 10, 2, 1, 'AMC', 3); "
assert abs(num(src + "x = info.cnUsed;") - 80 / (0.427 + 0.00573 * 80)) < 1e-9
assert num(src + "x = info.runoffDepthMm;") > 13.802480158730157
src = "[q, info] = scsrunoff(50, 80, 10, 2, 1, 'AMC', 1); "
assert abs(num(src + "x = info.cnUsed;") - 80 / (2.281 - 0.01281 * 80)) < 1e-9
assert num(src + "x = info.runoffDepthMm;") < 13.802480158730157
# Lambda 0.05 (modern) gives more runoff than 0.2.
src = "[q, info] = scsrunoff(50, 80, 10, 2, 1, 'Lambda', 0.05); "
assert abs(num(src + "x = info.initialAbstractionMm;") - 3.175) < 1e-9
assert num(src + "x = info.runoffDepthMm;") > 13.802480158730157
# Rational method: Q = C i A / 3.6 = 0.6*50*10/3.6 = 83.33 m3/s.
src = ("[q, info] = scsrunoff(50, 80, 10, 2, 1, 'IntensityMmH', 50, "
       "'RunoffCoeff', 0.6); ")
assert abs(num(src + "x = info.rationalPeakM3s;") - 83.3333333333) < 1e-9
# Times are interval midpoints spaced dt.
t = val(src + "x = info.timesH;", "x")
assert abs(t[0, 0] - 0.5) < 1e-12 and abs(t[0, 1] - t[0, 0] - 1) < 1e-12
expect_error("[q, info] = scsrunoff(50, 120, 10, 2, 1);")
expect_error("[q, info] = scsrunoff([-5 10], 80, 10, 2, 1);")
expect_error("[q, info] = scsrunoff(50, 80, -10, 2, 1);")
expect_error("[q, info] = scsrunoff(50, 80, 10, 2, 1, 'AMC', 4);")
expect_error("[q, info] = scsrunoff(50, 80, 10, 2, 1, 'IntensityMmH', 50);")
print("phase 667 scsrunoff: all tests passed")
