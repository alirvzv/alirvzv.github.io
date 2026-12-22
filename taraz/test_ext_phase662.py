#!/usr/bin/env python3
"""Phase 662 tests: mapproj. Known constants and round trips."""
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


# Mercator: origin, and x at lon 180 is pi*a = 20037508.342789244 m.
src = "[x, y] = mapproj(0, 0, 'Type', 'mercator'); "
assert abs(num(src + "z = x;", "z")) < 1e-9
assert abs(num(src + "z = y;", "z")) < 1e-6
src = "[x, y] = mapproj(0, 180, 'Type', 'mercator'); "
assert abs(num(src + "z = x;", "z") - 20037508.342789244) < 1e-6
# Mercator scale at lat 60 is 1/cos(60) = 2.
src = "[x, y, info] = mapproj(60, 10, 'Type', 'mercator'); "
assert abs(num(src + "z = info.scaleFactor;", "z") - 2.0) < 1e-12
# UTM: Tehran is zone 39 (central meridian 51E); a point on the
# central meridian at the equator is exactly (500000, 0), scale k0.
src = "[x, y, info] = mapproj(35.6892, 51.3890, 'Type', 'utm'); "
assert num(src + "z = info.zone;", "z") == 39
assert num(src + "z = info.centralMeridianDeg;", "z") == 51
assert 535000 < num(src + "z = x;", "z") < 535400
assert 3949300 < num(src + "z = y;", "z") < 3949800
src = "[x, y, info] = mapproj(0, 51, 'Type', 'utm'); "
assert abs(num(src + "z = x;", "z") - 500000) < 1e-6
assert abs(num(src + "z = y;", "z")) < 1e-6
assert abs(num(src + "z = info.scaleFactor;", "z") - 0.9996) < 1e-12
assert abs(num(src + "z = info.convergenceDeg;", "z")) < 1e-12
# Southern hemisphere gets the 10000000 m false northing.
src = "[x, y] = mapproj(-33.8688, 151.2093, 'Type', 'utm'); "
assert num(src + "z = y;", "z") > 6000000
# Round trips for every projection (forward then inverse in one run).
for typ, extra in [("utm", ", 'Zone', 39"), ("mercator", ""),
                   ("lambert", ", 'Lat1', 25, 'Lat2', 45, 'Lat0', 35, "
                    "'Lon0', 51"),
                   ("equirect", ", 'Lat1', 35, 'Lon0', 51"),
                   ("azimuthal", ", 'Lat0', 35, 'Lon0', 51")]:
    s = (f"[x, y] = mapproj(35.6892, 51.3890, 'Type', '{typ}'{extra}); "
         f"[la, lo] = mapproj(x, y, 'Type', '{typ}', 'Inverse', true"
         f"{extra}); ")
    assert abs(num(s + "z = la;", "z") - 35.6892) < 1e-7, typ
    assert abs(num(s + "z = lo;", "z") - 51.3890) < 1e-7, typ
# Southern UTM round trip.
s = ("[x, y, info] = mapproj(-33.8688, 151.2093, 'Type', 'utm'); "
     "[la, lo] = mapproj(x, y, 'Type', 'utm', 'Zone', 56, "
     "'Inverse', true, 'South', true); ")
assert abs(num(s + "z = la;", "z") + 33.8688) < 1e-7
assert abs(num(s + "z = lo;", "z") - 151.2093) < 1e-7
# Lambert scale is 1 on both standard parallels.
for la in (25, 45):
    s = (f"[x, y, info] = mapproj({la}, 51, 'Type', 'lambert', "
         "'Lat1', 25, 'Lat2', 45, 'Lat0', 35, 'Lon0', 51); ")
    assert abs(num(s + "z = info.scaleFactor;", "z") - 1.0) < 1e-9
# Azimuthal equidistant: distance from centre is true arc length;
# 1 degree of latitude from centre is a*pi/180 metres.
s = ("[x, y] = mapproj(36, 51, 'Type', 'azimuthal', 'Lat0', 35, "
     "'Lon0', 51); ")
assert abs(num(s + "z = x;", "z")) < 1e-6
assert abs(num(s + "z = y;", "z") - 6378137 * math.pi / 180) < 1e-6
# Vectorised input keeps shape.
s = "[x, y] = mapproj([0 10; 20 30], [51 52; 53 54], 'Type', 'utm'); "
assert val(s, "x").shape == (2, 2)
expect_error("[x, y] = mapproj(89, 0, 'Type', 'mercator');")
expect_error("[x, y] = mapproj(85, 0, 'Type', 'utm');")
expect_error("[x, y] = mapproj(0, 0, 'Type', 'bogus');")
expect_error("[la, lo] = mapproj(500000, 0, 'Type', 'utm', "
             "'Inverse', true);")
expect_error("[x, y] = mapproj(95, 0, 'Type', 'equirect');")
print("phase 662 mapproj: all tests passed")
