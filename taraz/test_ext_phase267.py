#!/usr/bin/env python3
"""Phase 267 tests: unitconv. Hand-computed expected values."""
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

assert num("x = unitconv(100, 'C', 'F');") == 212
assert num("x = unitconv(-40, 'C', 'F');") == -40
assert abs(num("x = unitconv(0, 'K', 'C');") - (-273.15)) < 1e-12
assert abs(num("x = unitconv(1, 'mi', 'm');") - 1609.344) < 1e-9
assert abs(num("x = unitconv(1, 'in', 'mm');") - 25.4) < 1e-12
assert abs(num("x = unitconv(1, 'lb', 'kg');") - 0.45359237) < 1e-12
assert abs(num("x = unitconv(1, 'atm', 'Pa');") - 101325) < 1e-9
assert abs(num("x = unitconv(760, 'mmHg', 'atm');") - 1) < 0.001
assert abs(num("x = unitconv(2.5, 'km', 'm');") - 2500) < 1e-12
# Vectorised over a matrix, shape preserved.
y = val("x = unitconv([0 100; 50 25], 'C', 'F');", "x")
assert y.shape == (2, 2)
assert abs(y[0, 1] - 212) < 1e-12 and abs(y[1, 0] - 122) < 1e-12
# Case-insensitive unit names.
assert abs(num("x = unitconv(1, 'KM', 'M');") - 1000) < 1e-12
expect_error("x = unitconv(1, 'm', 'kg');")
expect_error("x = unitconv(1, 'm', 'furlong');")
expect_error("x = unitconv(-300, 'C', 'K');")
expect_error("x = unitconv('a', 'm', 'km');")
print("phase 267 unitconv: all tests passed")
