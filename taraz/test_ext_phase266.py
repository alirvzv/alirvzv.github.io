#!/usr/bin/env python3
"""Phase 266 tests: cronnext. Hand-computed expected values."""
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

# 2026-12-22 is a Tuesday; weekday 09:30 from Tuesday noon -> Wednesday.
assert val("[x, w] = cronnext('30 9 * * MON-FRI', '2026-12-22 12:00');",
           "x") == "2026-12-23 09:30"
assert num("[n, x] = cronnext('30 9 * * MON-FRI', '2026-12-22 12:00');") \
    == 21.5 * 60
# Step field.
assert val("[x, w] = cronnext('*/15 * * * *', '2026-12-22 12:07');",
           "x") == "2026-12-22 12:15"
assert num("[n, x] = cronnext('*/15 * * * *', '2026-12-22 12:07');") == 8
# Strictly after: an exact match rolls to the next day.
assert val("[x, w] = cronnext('0 12 * * *', '2026-12-22 12:00');",
           "x") == "2026-12-23 12:00"
# Leap day resolves across years.
assert val("[x, w] = cronnext('0 0 29 2 *', '2027-03-01 00:00');",
           "x") == "2028-02-29 00:00"
# DOM/DOW OR semantics: 1st of month OR Monday -> Mon 2026-12-28 first.
assert val("[x, w] = cronnext('0 0 1 * MON', '2026-12-22 12:00');",
           "x") == "2026-12-28 00:00"
# Weekday 7 is Sunday; month names work.
assert val("[x, w] = cronnext('0 9 * * 7', '2026-12-22 12:00');",
           "x") == "2026-12-27 09:00"
assert val("[x, w] = cronnext('0 0 1 JAN *', '2026-12-22 12:00');",
           "x") == "2027-01-01 00:00"
# Numeric start vector [Y M D h m].
assert val("[x, w] = cronnext('0 9 * * *', [2026 12 22 12 0]);",
           "x") == "2026-12-23 09:00"
expect_error("[n, w] = cronnext('61 * * * *', '2026-12-22 12:00');")
expect_error("[n, w] = cronnext('* * * *', '2026-12-22 12:00');")
expect_error("[n, w] = cronnext('0 0 30 2 *', '2026-12-22 12:00');")
expect_error("[n, w] = cronnext('0 9 * * *', 'not-a-date');")
print("phase 266 cronnext: all tests passed")
