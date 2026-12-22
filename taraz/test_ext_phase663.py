#!/usr/bin/env python3
"""Phase 663 tests: revgeocode. Known city coordinates."""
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


# Exact Tehran coordinates resolve to Tehran at distance zero.
src = "[name, info] = revgeocode(35.6892, 51.3890, 'K', 3); "
assert val(src, "name") == "تهران"
assert abs(num(src + "x = info.distanceKm;")) < 1e-9
assert num(src + "x = info.gazetteerSize;") == 31
kd = val(src + "x = info.kDistancesKm;", "x")
assert kd.shape == (1, 3) and kd[0, 0] < kd[0, 1] < kd[0, 2]
# Second nearest to Tehran is Karaj, roughly 44 km west-northwest.
kn = val(src + "x = info.kNames{2};", "x")
assert kn == "کرج"
assert 40 < kd[0, 1] < 48
kb = val(src + "x = info.kBearingsDeg;", "x")
assert 260 < kb[0, 1] < 300
# Isfahan coordinates from the geodist example resolve to Isfahan.
src = "[name, info] = revgeocode(32.6546, 51.6680); "
assert val(src, "name") == "اصفهان"
assert val(src + "x = info.nameEn;", "x") == "Isfahan"
# A point half a degree north of Tehran: still Tehran, ~55.6 km,
# bearing back to Tehran due south.
src = "[name, info] = revgeocode(36.1892, 51.3890); "
assert val(src, "name") == "تهران"
assert abs(num(src + "x = info.distanceKm;") - 55.598) < 0.3
assert abs(num(src + "x = info.bearingDeg;") - 180) < 1
# MaxDistanceKm: mid-desert point far from every capital.
src = ("[name, info] = revgeocode(32.0, 55.0, 'MaxDistanceKm', 50); ")
assert val(src, "name") == ""
assert bool(val(src + "x = info.withinRadius;", "x")[0, 0]) is False
assert num(src + "x = info.distanceKm;") > 50
# Forward geocoding: Persian, English, substring, Arabic spelling.
src = "[la, lo, info] = revgeocode('مشهد'); "
assert abs(num(src + "x = la;") - 36.2605) < 1e-9
assert abs(num(src + "x = lo;") - 59.6168) < 1e-9
src = "[la, lo] = revgeocode('Shiraz'); "
assert abs(num(src + "x = la;") - 29.5918) < 1e-9
src = "[la, lo, info] = revgeocode('بندر'); "
assert val(src + "x = info.name;", "x") == "بندرعباس"
src = "[la, lo, info] = revgeocode('كرمانشاه'); "
assert val(src + "x = info.name;", "x") == "کرمانشاه"
# Vector reverse geocoding.
src = "[names, info] = revgeocode([35.6892 32.6546], [51.3890 51.6680]); "
assert val(src + "x = names{1};", "x") == "تهران"
assert val(src + "x = names{2};", "x") == "اصفهان"
d = val(src + "x = info.distanceKm;", "x")
assert d.shape == (1, 2) and abs(d[0, 0]) < 1e-9
# Custom gazetteer replaces the built-in one.
src = ("[name, info] = revgeocode(0.1, 0.1, 'Places', "
       "[0 0; 10 10], 'Names', {'alpha', 'beta'}); ")
assert val(src, "name") == "alpha"
assert num(src + "x = info.gazetteerSize;") == 2
assert abs(num(src + "x = info.distanceKm;")
           - math.radians(math.sqrt(0.02)) * 6371.0088) < 0.01
src = ("[la, lo] = revgeocode('beta', 'Places', [0 0; 10 10], "
       "'Names', {'alpha', 'beta'}); ")
assert num(src + "x = la;") == 10
expect_error("[la, lo] = revgeocode('لندن');")
expect_error("[name, info] = revgeocode(95, 51);")
expect_error("[name, info] = revgeocode(35, 51, 'K', 99);")
expect_error("[name, info] = revgeocode(35, 51, 'Places', [0 0]);")
print("phase 663 revgeocode: all tests passed")
