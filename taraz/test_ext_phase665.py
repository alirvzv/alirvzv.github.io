#!/usr/bin/env python3
"""Phase 665 tests: wxindices. Published reference values."""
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


# Saturated air: dew point equals temperature, deficit zero.
src = "[td, info] = wxindices(20, 100, 0, 1013.25); "
assert abs(num(src + "x = td;") - 20) < 1e-9
assert abs(num(src + "x = info.vapourDeficitHpa;")) < 1e-9
# Saturation vapour pressure at 20 C is 23.37 hPa (standard tables);
# absolute humidity at saturation is about 17.3 g/m3.
assert abs(num(src + "x = info.satVapourHpa;") - 23.37) < 0.05
assert abs(num(src + "x = info.absoluteHumidityGm3;") - 17.3) < 0.2
# Dew point at 30 C / 50 % is about 18.4 C.
src = "[td, info] = wxindices(30, 50, 10, 1013.25); "
assert abs(num(src + "x = td;") - 18.46) < 0.1
# Wet bulb lies between dew point and temperature.
wet = num(src + "x = info.wetBulbC;")
assert 18.46 < wet < 30
# Cloud base about 125 m per degree of spread: 125*(30-18.46).
assert abs(num(src + "x = info.cloudBaseM;") - 125 * (30 - 18.458)) < 5
# Heat index: 90 F (32.22 C) at 70 % feels like about 105 F (40.6 C).
src = "[td, info] = wxindices(32.2222, 70, 5, 1013.25); "
assert abs(num(src + "x = info.heatIndexC;") - 40.6) < 0.6
# Wind chill: -10 C at 30 km/h is about -19.5 C (NWS chart).
src = "[td, info] = wxindices(-10, 80, 30, 1000); "
assert abs(num(src + "x = info.windChillC;") - (-19.5)) < 0.2
# Wind chill is not applied in warm or calm conditions.
src = "[td, info] = wxindices(20, 50, 60, 1013.25); "
assert num(src + "x = info.windChillC;") == 20
src = "[td, info] = wxindices(0, 50, 2, 1013.25); "
assert num(src + "x = info.windChillC;") == 0
# Frost point exceeds dew point below freezing.
src = "[td, info] = wxindices(-5, 80, 5, 1000); "
assert num(src + "x = info.frostpointC;") > num(src + "x = td;")
# Standard density at 15 C, dry-ish sea level is near 1.225 kg/m3;
# density altitude near zero there.
src = "[td, info] = wxindices(15, 0.01, 0, 1013.25); "
assert abs(num(src + "x = info.airDensityKgm3;") - 1.225) < 0.01
assert abs(num(src + "x = info.densityAltitudeM;")) < 60
# Hot high station: density altitude well above pressure altitude.
src = "[td, info] = wxindices(35, 30, 5, 850); "
assert num(src + "x = info.densityAltitudeM;") > 1800
# Mixing ratio at 20 C saturated, 1013 hPa: 622*23.37/(1013-23.4).
src = "[td, info] = wxindices(20, 100, 0, 1013.25); "
assert abs(num(src + "x = info.mixingRatioGkg;")
           - 622 * 23.369 / (1013.25 - 23.369)) < 0.05
# Virtual temperature exceeds temperature in moist air.
assert num(src + "x = info.virtualTempC;") > 20
# Vectorised with broadcasting.
src = "[td, info] = wxindices([20 30], 50, 10, 1013.25); "
td = val(src, "td")
assert td.shape == (1, 2) and td[0, 1] > td[0, 0]
expect_error("[td, info] = wxindices(20, 0, 5, 1013);")
expect_error("[td, info] = wxindices(20, 120, 5, 1013);")
expect_error("[td, info] = wxindices(80, 50, 5, 1013);")
expect_error("[td, info] = wxindices(20, 50, -5, 1013);")
print("phase 665 wxindices: all tests passed")
