#!/usr/bin/env python3
"""Phase 582 tests: duration2. Hand-computed calendar results."""
import numpy as np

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


# Decomposition: 2 days 3h 4m 5s.
src = "d = days(2) + hours(3) + minutes(4) + seconds(5); info = duration2(d); "
assert num(src + "x = info.days;") == 2
assert num(src + "x = info.hours;") == 3
assert num(src + "x = info.minutes;") == 4
assert abs(num(src + "x = info.seconds;") - 5) < 1e-6
assert abs(num(src + "x = info.totalHours;")
           - (48 + 3 + 4 / 60 + 5 / 3600)) < 1e-9
# Negative duration keeps sign separate.
src = "info = duration2(-hours(25)); "
assert num(src + "x = info.sign;") == -1
assert num(src + "x = info.days;") == 1
assert num(src + "x = info.hours;") == 1
assert num(src + "x = info.totalDays;") < 0

# Month-end clamp: 31 Jan 2026 + 1 month = 28 Feb 2026 (not leap);
# 31 Jan 2024 + 1 month = 29 Feb 2024 (leap).
src = ("dt = datetime(2026,1,31); dt2 = duration2(dt, 'AddMonths', 1); "
       "x = month(dt2); y = day(dt2); ")
assert num(src) == 2 and num(src, "y") == 28
src = ("dt = datetime(2024,1,31); dt2 = duration2(dt, 'AddMonths', 1); "
       "x = day(dt2); ")
assert num(src) == 29
# 29 Feb 2024 + 1 year = 28 Feb 2025.
src = ("dt = datetime(2024,2,29); dt2 = duration2(dt, 'AddYears', 1); "
       "x = year(dt2); y = day(dt2); ")
assert num(src) == 2025 and num(src, "y") == 28
# Negative months across year boundary.
src = ("dt = datetime(2026,1,15); dt2 = duration2(dt, 'AddMonths', -2); "
       "x = year(dt2); y = month(dt2); ")
assert num(src) == 2025 and num(src, "y") == 11

# Business days: 2026-01-01 is Thursday. +1 bus = Fri 2 Jan,
# +2 bus = Mon 5 Jan (weekend skipped).
src = ("dt = datetime(2026,1,1); dt2 = duration2(dt, "
       "'AddBusinessDays', 2); x = day(dt2); ")
assert num(src) == 5
# With Fri 2 Jan a holiday, +1 bus = Mon 5 Jan.
src = ("dt = datetime(2026,1,1); dt2 = duration2(dt, "
       "'AddBusinessDays', 1, 'Holidays', {'2026-01-02'}); "
       "x = day(dt2); ")
assert num(src) == 5
# Backwards: Mon 5 Jan -1 bus = Fri 2 Jan.
src = ("dt = datetime(2026,1,5); dt2 = duration2(dt, "
       "'AddBusinessDays', -1); x = day(dt2); ")
assert num(src) == 2

# Snap to month end/start.
src = ("dt = datetime(2026,2,10,15,30,0); dt2 = duration2(dt, "
       "'SnapTo', 'monthend'); x = day(dt2); y = hour(dt2); ")
assert num(src) == 28 and num(src, "y") == 0
src = ("dt = datetime(2026,2,10); dt2 = duration2(dt, 'SnapTo', "
       "'monthstart'); x = day(dt2); ")
assert num(src) == 1

# Combined: 31 Jan +1 month clamp 28 Feb, then +1 day = 1 Mar.
src = ("dt = datetime(2026,1,31); dt2 = duration2(dt, 'AddMonths', 1, "
       "'AddDays', 1); x = month(dt2); y = day(dt2); ")
assert num(src) == 3 and num(src, "y") == 1

expect_error("x = duration2(days(1), 'AddMonths', 1);")
expect_error("x = duration2(datetime(2026,1,1), 'AddMonths', 1.5);")
expect_error("x = duration2([1 2]);")
print("phase 582 duration2: all tests passed")
