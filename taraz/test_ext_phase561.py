#!/usr/bin/env python3
"""Phase 561 tests: demandforecast. Hand-computed expected values."""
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

# Perfect seasonal pattern [10 20 30 40] x6, season 4: the forecast
# must repeat the pattern exactly (seasonal naive / Holt-Winters).
src = "[fc, info] = demandforecast(repmat([10 20 30 40], 1, 6), 4, 'Season', 4); "
fc = val(src + "x = fc;", "x").ravel()
assert np.allclose(fc, [10, 20, 30, 40], atol=1e-6), fc
assert val(src + "x = info.chosenName;", "x") in ("seasonalNaive", "holtWinters")
assert float(val(src + "x = info.sigma;", "x")[0, 0]) < 1e-6
lo = val(src + "x = info.lower;", "x").ravel()
up = val(src + "x = info.upper;", "x").ravel()
assert np.all(lo <= fc + 1e-9) and np.all(up >= fc - 1e-9)

# Perfect linear trend y = 10 + 2t, t=1..24: next values 60, 62, 64.
src = "[fc, info] = demandforecast(10 + 2*(1:24), 3); "
fc = val(src + "x = fc;", "x").ravel()
assert np.allclose(fc, [60, 62, 64], atol=1e-6), fc

# Constant demand forecasts itself, zero-width interval.
src = "[fc, info] = demandforecast(5*ones(1, 16), 3); "
assert np.allclose(val(src + "x = fc;", "x").ravel(), [5, 5, 5])
assert float(val(src + "x = info.sigma;", "x")[0, 0]) == 0.0

# Intermittent demand: forecast finite, nonnegative, below the spike.
y = "[0 0 12 0 0 0 9 0 0 15 0 0 0 11 0 0 0 13 0 0]"
src = f"[fc, info] = demandforecast({y}, 4); "
fc = val(src + "x = fc;", "x").ravel()
assert np.all(np.isfinite(fc)) and np.all(fc >= 0) and np.all(fc < 12), fc
cv = val(src + "x = info.cvRmse;", "x").ravel()
# Seasonal models are inapplicable at Season=1 (cvRmse = Inf there).
assert cv.size == 7 and np.isinf(cv[1]) and np.isinf(cv[4])
assert np.all(np.isfinite(np.delete(cv, [1, 4])))

# Noisy level series: forecast near the level, interval brackets it.
src = "[fc, info] = demandforecast([98 102 101 99 100 103 97 100 102 98 101 100], 2); "
fc = val(src + "x = fc;", "x").ravel()
assert np.all(np.abs(fc - 100) < 5), fc
assert float(val(src + "x = info.sigma;", "x")[0, 0]) > 0

expect_error("[fc, info] = demandforecast([1 2 3], 2);")          # too short
expect_error("[fc, info] = demandforecast([1 -2 3 4 5 6 7 8 9], 2);")
expect_error("[fc, info] = demandforecast(ones(1, 12), 0);")      # horizon
expect_error("[fc, info] = demandforecast(ones(1, 12), 2, 'Season', 0);")
expect_error("[fc, info] = demandforecast(ones(1, 12), 2, 'Bogus', 1);")
print("phase 561 demandforecast: all tests passed")
