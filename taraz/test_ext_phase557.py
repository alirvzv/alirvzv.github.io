#!/usr/bin/env python3
"""Phase 557 tests: noiseexposure. Hand-computed expected values."""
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

# OSHA 90/5: allowed at 90 dBA = 8h, at 80 = 8*2^2 = 32h;
# dose = 100*(4/8 + 4/32) = 62.5%; TWA = 90 + 5*log2(0.625)
# = 86.61; Leq = 10*log10((4e9 + 4e8)/8) = 87.40.
src = "[twa, info] = noiseexposure([90 80], [4 4], 90, 5); "
assert abs(num(src + "x = info.dosePct;") - 62.5) < 1e-9
assert abs(num(src + "x = twa;") - (90 + 5*(-0.678071905))) < 1e-6
assert abs(num(src + "x = info.leqDbA;") - 87.4036) < 1e-3
allowed = val(src + "x = info.allowedHours;", "x")
assert [float(v) for v in allowed[0]] == [8, 32]
assert bool(val(src + "x = info.overLimit;", "x")[0, 0]) is False
# NIOSH default: 8h at the 85 dBA criterion is exactly 100% dose.
src2 = "[twa, i] = noiseexposure(85, 8); "
assert abs(num(src2 + "x = i.dosePct;") - 100) < 1e-9
assert abs(num(src2 + "x = twa;") - 85) < 1e-9
# 8h at 88 dBA under NIOSH 3 dB exchange is 200% dose, over limit.
src3 = "[twa, i] = noiseexposure(88, 8); "
assert abs(num(src3 + "x = i.dosePct;") - 200) < 1e-9
assert bool(val(src3 + "x = i.overLimit;", "x")[0, 0]) is True
expect_error("[t, i] = noiseexposure([90 80], [4]);")
expect_error("[t, i] = noiseexposure(90, -1);")
print("phase 557 noiseexposure: all tests passed")
