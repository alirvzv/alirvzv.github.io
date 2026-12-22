#!/usr/bin/env python3
"""Phase 670 tests: calconvert. Historical anchor dates."""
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


# Nowruz 1403 = 20 March 2024, a Wednesday.
src = ("[out, info] = calconvert('2024-03-20', 'From', 'gregorian', "
       "'To', 'jalali'); ")
assert val(src, "out") == "1403-01-01"
assert val(src + "x = info.weekdayFa;", "x") == "چهارشنبه"
assert num(src + "x = info.weekday;") == 4
assert num(src + "x = info.dayOfYear;") == 80  # leap year: 31+29+20
assert bool(val(src + "x = info.isLeap;", "x")[0, 0]) is True
# 22 Bahman 1357 = 11 February 1979, a Sunday.
src = ("[out, info] = calconvert('1357-11-22', 'From', 'jalali', "
       "'To', 'gregorian'); ")
assert val(src, "out") == "1979-02-11"
assert val(src + "x = info.weekdayFa;", "x") == "یکشنبه"
# 1 January 2000 = 11 Dey 1378, a Saturday; JDN 2451545.
src = "[out, info] = calconvert('2000-01-01'); "
assert val(src, "out") == "1378-10-11"
assert num(src + "x = info.julianDayNumber;") == 2451545
assert val(src + "x = info.weekdayFa;", "x") == "شنبه"
# 1403 is a Jalali leap year: 30 Esfand 1403 = 20 March 2025 and
# Nowruz 1404 = 21 March 2025.
src = ("[out, info] = calconvert('1403-12-30', 'From', 'jalali', "
       "'To', 'gregorian'); ")
assert val(src, "out") == "2025-03-20"
assert num(src + "x = info.daysInYear;") == 366
assert num(src + "x = info.daysInMonth;") == 30
src = "[out, info] = calconvert('2025-03-21'); "
assert val(src, "out") == "1404-01-01"
# Round trips through every calendar pair.
for cal in ("jalali", "islamic", "julian", "gregorian"):
    s = (f"[mid, info] = calconvert('2026-12-22', 'To', '{cal}'); "
         f"[back, info2] = calconvert(mid, 'From', '{cal}', "
         "'To', 'gregorian'); ")
    assert val(s, "back") == "2026-12-22", cal
# 1 Ramadan 1445 (tabular) = 11 March 2024.
src = ("[out, info] = calconvert('1445-09-01', 'From', 'islamic', "
       "'To', 'gregorian'); ")
assert val(src, "out") == "2024-03-11"
# Julian calendar lags Gregorian by 13 days in 2000.
src = ("[out, info] = calconvert('2000-01-01', 'From', 'julian', "
       "'To', 'gregorian'); ")
assert val(src, "out") == "2000-01-14"
# All four renderings of one day agree in info.
src = "[out, info] = calconvert('2024-03-20'); "
assert val(src + "x = info.gregorian;", "x") == "2024-03-20"
assert val(src + "x = info.jalali;", "x") == "1403-01-01"
assert val(src + "x = info.julian;", "x") == "2024-03-07"
assert val(src + "x = info.islamic;", "x") == "1445-09-10"
# Vector input and Persian calendar names.
src = ("[out, info] = calconvert([1403 1 1], 'From', 'شمسی', "
       "'To', 'میلادی'); ")
assert val(src, "out") == "2024-03-20"
assert num(src + "x = info.year;") == 2024
# Month lengths: Shahrivar 31, Mehr 30, Esfand common year 29.
src = "[out, info] = calconvert('1404-06-01', 'From', 'jalali'); "
assert num(src + "x = info.daysInMonth;") == 31
src = "[out, info] = calconvert('1404-07-01', 'From', 'jalali'); "
assert num(src + "x = info.daysInMonth;") == 30
src = "[out, info] = calconvert('1404-12-01', 'From', 'jalali'); "
assert num(src + "x = info.daysInMonth;") == 29
assert num(src + "x = info.daysInYear;") == 365
expect_error("[out, info] = calconvert('1404-12-30', 'From', 'jalali');")
expect_error("[out, info] = calconvert('2023-02-29');")
expect_error("[out, info] = calconvert('2024-13-01');")
expect_error("[out, info] = calconvert('20/03/2024');")
expect_error("[out, info] = calconvert('2024-03-20', 'To', 'hebrew');")
print("phase 670 calconvert: all tests passed")
