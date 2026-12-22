#!/usr/bin/env python3
"""Phase 268 tests: geodist. Hand-computed expected values."""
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

# One degree along the equator: R*pi/180 with R = 6371.0088 km.
deg_km = 6371.0088 * math.pi / 180
assert abs(num("[x, b] = geodist(0, 0, 0, 1);") - deg_km) < 1e-9
assert abs(num("[d, x] = geodist(0, 0, 0, 1);") - 90) < 1e-9
assert abs(num("[d, x] = geodist(0, 0, 1, 0);") - 0) < 1e-9
assert abs(num("[x, b] = geodist(0, 0, 0, 180);")
           - math.pi * 6371.0088) < 1e-9
assert num("[x, b] = geodist(35.7, 51.4, 35.7, 51.4);") == 0
# Tehran -> Isfahan is about 338 km, almost due south.
d = num("[x, b] = geodist(35.6892, 51.3890, 32.6546, 51.6680);")
b = num("[d, x] = geodist(35.6892, 51.3890, 32.6546, 51.6680);")
assert 330 < d < 345 and 170 < b < 180
# geodest due north one degree, and a geodist/geodest round trip.
assert abs(num("[x, lo] = geodest(0, 0, 0, 111.1950802335329);") - 1) < 1e-9
assert abs(num("[la, x] = geodest(0, 0, 90, 111.1950802335329);") - 1) < 1e-9
src = ("[la, lo] = geodest(35.6892, 51.3890, 175.57117260127234, "
       "338.4068591449274); [x, b] = geodist(35.6892, 51.3890, la, lo);")
assert abs(num(src) - 338.4068591449274) < 1e-6
expect_error("[d, b] = geodist(91, 0, 0, 0);")
expect_error("[d, b] = geodist(0, 0, 0, 181);")
expect_error("[la, lo] = geodest(0, 0, 90, -5);")
print("phase 268 geodist: all tests passed")
