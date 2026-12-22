#!/usr/bin/env python3
"""Phase 581 tests: datetime2. Known offsets and DST dates."""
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


# UTC noon -> Tehran 15:30 same day (+3.5).
src = ("dt = datetime(2026,1,15,12,0,0); [dt2, info] = datetime2(dt); "
       "x = hour(dt2); y = minute(dt2); ")
assert num(src) == 15 and num(src, "y") == 30
assert num(src + "x = info.toOffsetHours;") == 3.5

# Berlin summer (CEST +2) 12:00 -> UTC 10:00 -> Tehran 13:30.
src = ("dt = datetime(2026,6,21,12,0,0); [dt2, info] = "
       "datetime2(dt, 'FromZone', 'Europe/Berlin', 'ToZone', "
       "'Asia/Tehran'); x = hour(dt2); y = minute(dt2); ")
assert num(src) == 13 and num(src, "y") == 30
assert num(src + "x = info.fromOffsetHours;") == 2
# Berlin winter (CET +1) 12:00 -> Tehran 14:30.
src = ("dt = datetime(2026,1,21,12,0,0); [dt2, info] = "
       "datetime2(dt, 'FromZone', 'Europe/Berlin', 'ToZone', "
       "'Asia/Tehran'); x = hour(dt2); ")
assert num(src) == 14
assert num(src + "x = info.fromOffsetHours;") == 1

# New York: 2026 DST starts Sun 8 Mar, ends Sun 1 Nov.
# 7 Mar 12:00 EST(-5) -> UTC 17:00; 9 Mar 12:00 EDT(-4) -> UTC 16:00.
for day, want_hour, want_off in ((7, 17, -5), (9, 16, -4)):
    src = (f"dt = datetime(2026,3,{day},12,0,0); [dt2, info] = "
           "datetime2(dt, 'FromZone', 'America/New_York', 'ToZone', "
           "'UTC'); x = hour(dt2); ")
    assert num(src) == want_hour, day
    assert num(src + "x = info.fromOffsetHours;") == want_off, day

# London summer BST +1, winter GMT 0.
src = ("dt = datetime(2026,7,1,12,0,0); [dt2, info] = datetime2(dt, "
       "'FromZone', 'Europe/London', 'ToZone', 'UTC'); x = hour(dt2); ")
assert num(src) == 11
assert bool(val(src + "x = info.fromIsDST;", "x")[0, 0]) is True

# Sydney: January is DST (+11), July standard (+10).
src = ("dt = datetime(2026,1,15,12,0,0); [dt2, info] = datetime2(dt, "
       "'FromZone', 'Australia/Sydney', 'ToZone', 'UTC'); x = hour(dt2); ")
assert num(src) == 1
src = ("dt = datetime(2026,7,15,12,0,0); [dt2, info] = datetime2(dt, "
       "'FromZone', 'Australia/Sydney', 'ToZone', 'UTC'); x = hour(dt2); ")
assert num(src) == 2

# Explicit offset and round trip Tehran->Berlin->Tehran identity.
src = ("dt = datetime(2026,6,21,12,0,0); dt2 = datetime2(dt, "
       "'FromZone', 'UTC+3:30', 'ToZone', 'UTC'); x = hour(dt2); "
       "y = minute(dt2); ")
assert num(src) == 8 and num(src, "y") == 30
src = ("dt = datetime(2026,6,21,12,0,0); a = datetime2(dt, "
       "'FromZone', 'Asia/Tehran', 'ToZone', 'Europe/Berlin'); "
       "b = datetime2(a, 'FromZone', 'Europe/Berlin', 'ToZone', "
       "'Asia/Tehran'); x = hour(b); ")
assert num(src) == 12

# Day of year / ISO week: 2026-01-01 is Thursday, ISO week 1, doy 1.
src = ("dt = datetime(2026,1,1,0,0,0); [dt2, info] = datetime2(dt, "
       "'FromZone', 'UTC', 'ToZone', 'UTC'); ")
assert num(src + "x = info.dayOfYear;") == 1
assert num(src + "x = info.isoWeek;") == 1
assert bool(val(src + "x = info.isWeekend;", "x")[0, 0]) is False
# 2026-12-31 doy 365 (not leap).
src = ("dt = datetime(2026,12,31,0,0,0); [dt2, info] = datetime2(dt, "
       "'FromZone', 'UTC', 'ToZone', 'UTC'); ")
assert num(src + "x = info.dayOfYear;") == 365

expect_error("dt2 = datetime2(datetime(2026,1,1), 'ToZone', 'Mars/Olympus');")
expect_error("dt2 = datetime2([2026 1 1]);")
print("phase 581 datetime2: all tests passed")
