#!/usr/bin/env python3
"""Phase 269 tests: sunpos. Hand-computed expected values."""
import math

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

# Tehran, summer solstice noon local (UTC+3:30): declination +23.44,
# elevation = 90 - |35.6892 - 23.44| = 77.75, azimuth near south.
src = "[az, el, info] = sunpos('2026-06-21 12:00', 35.6892, 51.3890, 3.5); "
assert abs(num(src + "x = info.declinationDeg;") - 23.44) < 0.1
assert abs(num(src + "x = el;") - 77.75) < 0.3
assert 165 < num(src + "x = az;") < 195
assert bool(val(src + "x = info.isDay;", "x")[0, 0]) is True
# Day length in Tehran at the solstice is about 14.6 hours.
assert abs(num(src + "x = info.dayLengthHours;") - 14.6) < 0.2
sr = val(src + "x = info.sunrise;", "x")
ss = val(src + "x = info.sunset;", "x")
assert sr < "06:00" < ss and ss > "19:00"
# Winter solstice noon elevation: 90 - (35.6892 + 23.44) = 30.87.
srcw = "[az, el] = sunpos('2026-12-21 12:00', 35.6892, 51.3890, 3.5); "
assert abs(num(srcw + "x = el;") - 30.87) < 0.3
# Equator at equinox noon UTC: sun almost overhead.
srce = "[az, el] = sunpos('2026-03-20 12:00', 0, 0, 0); "
assert num(srce + "x = el;") > 85
# Midnight: sun well below the horizon.
srcn = "[az, el, info] = sunpos('2026-06-21 00:00', 35.6892, 51.3890, 3.5); "
assert num(srcn + "x = el;") < 0
assert bool(val(srcn + "x = info.isDay;", "x")[0, 0]) is False
expect_error("[az, el] = sunpos('2026-06-21 12:00', 95, 51.39, 3.5);")
expect_error("[az, el] = sunpos('21/06/2026', 35.69, 51.39, 3.5);")
expect_error("[az, el] = sunpos('2026-06-21 12:00', 35.69, 51.39, 20);")
print("phase 269 sunpos: all tests passed")
