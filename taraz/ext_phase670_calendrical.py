"""Phase 670: calconvert -- world calendar conversion.

Gregorian, Jalali (Persian, arithmetic Birashk/jalaali algorithm
with its break years), tabular Islamic (civil) and Julian calendars
converted through the Julian day number, with weekday, day of year,
month/year lengths and leap status, and every calendar's rendering
of the same day in the info struct.  Invalid dates (30 Esfand in a
common year, 29 February in a common year) are rejected.
"""
import math

_BREAKS = [-61, 9, 38, 199, 426, 686, 756, 818, 1111, 1181, 1210,
           1635, 2060, 2097, 2192, 2262, 2324, 2394, 2456, 3178]
_WEEKDAY_FA = ["یکشنبه", "دوشنبه", "سه‌شنبه", "چهارشنبه", "پنجشنبه",
               "جمعه", "شنبه"]


def _div(a, b):
    return math.trunc(a / b)


def _mod(a, b):
    return a - _div(a, b) * b


def _greg_to_jdn(y, m, d):
    a = (14 - m) // 12
    yy = y + 4800 - a
    mm = m + 12 * a - 3
    return (d + (153 * mm + 2) // 5 + 365 * yy + yy // 4
            - yy // 100 + yy // 400 - 32045)


def _jdn_to_greg(jdn):
    a = jdn + 32044
    b = (4 * a + 3) // 146097
    c = a - (146097 * b) // 4
    dd = (4 * c + 3) // 1461
    e = c - (1461 * dd) // 4
    mm = (5 * e + 2) // 153
    day = e - (153 * mm + 2) // 5 + 1
    month = mm + 3 - 12 * (mm // 10)
    year = 100 * b + dd - 4800 + (mm // 10)
    return year, month, day


def _julian_to_jdn(y, m, d):
    a = (14 - m) // 12
    yy = y + 4800 - a
    mm = m + 12 * a - 3
    return d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - 32083


def _jdn_to_julian(jdn):
    c = jdn + 32082
    dd = (4 * c + 3) // 1461
    e = c - (1461 * dd) // 4
    mm = (5 * e + 2) // 153
    day = e - (153 * mm + 2) // 5 + 1
    month = mm + 3 - 12 * (mm // 10)
    year = dd - 4800 + (mm // 10)
    return year, month, day


def _jal_cal(jy):
    bl = len(_BREAKS)
    gy = jy + 621
    leap_j = -14
    jp = _BREAKS[0]
    jump = 0
    for i in range(1, bl):
        jm = _BREAKS[i]
        jump = jm - jp
        if jy < jm:
            break
        leap_j += _div(jump, 33) * 8 + _div(_mod(jump, 33), 4)
        jp = jm
    n = jy - jp
    leap_j += _div(n, 33) * 8 + _div(_mod(n, 33) + 3, 4)
    if _mod(jump, 33) == 4 and jump - n == 4:
        leap_j += 1
    leap_g = _div(gy, 4) - _div((_div(gy, 100) + 1) * 3, 4) - 150
    march = 20 + leap_j - leap_g
    if jump - n < 6:
        n = n - jump + _div(jump + 4, 33) * 33
    leap = _mod(_mod(n + 1, 33) - 1, 4)
    if leap == -1:
        leap = 4
    return leap, gy, march


def _jalali_to_jdn(jy, jm, jd):
    _, gy, march = _jal_cal(jy)
    return (_greg_to_jdn(gy, 3, march) + (jm - 1) * 31
            - _div(jm, 7) * (jm - 7) + jd - 1)


def _jdn_to_jalali(jdn):
    gy = _jdn_to_greg(jdn)[0]
    jy = gy - 621
    leap, _, march = _jal_cal(jy)
    jdn1f = _greg_to_jdn(gy, 3, march)
    k = jdn - jdn1f
    if k >= 0:
        if k <= 185:
            return jy, 1 + _div(k, 31), _mod(k, 31) + 1
        k -= 186
        return jy, 7 + _div(k, 30), _mod(k, 30) + 1
    jy -= 1
    k += 179
    if leap == 1:
        k += 1
    return jy, 7 + _div(k, 30), _mod(k, 30) + 1


def _islamic_to_jdn(y, m, d):
    return (d + math.ceil(29.5 * (m - 1)) + 354 * (y - 1)
            + (3 + 11 * y) // 30 + 1948439)


def _jdn_to_islamic(jdn):
    y = (30 * (jdn - 1948439)) // 10631 + 1
    while _islamic_to_jdn(y + 1, 1, 1) <= jdn:
        y += 1
    while _islamic_to_jdn(y, 1, 1) > jdn:
        y -= 1
    m = 1
    while m < 12 and _islamic_to_jdn(y, m + 1, 1) <= jdn:
        m += 1
    d = jdn - _islamic_to_jdn(y, m, 1) + 1
    return y, m, d


def _is_leap(cal, y):
    if cal == "gregorian":
        return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
    if cal == "julian":
        return y % 4 == 0
    if cal == "jalali":
        return _jal_cal(y)[0] == 0
    return (11 * y + 14) % 30 < 11  # islamic tabular


def _month_days(cal, y, m):
    if cal in ("gregorian", "julian"):
        if m == 2:
            return 29 if _is_leap(cal, y) else 28
        return 30 if m in (4, 6, 9, 11) else 31
    if cal == "jalali":
        if m <= 6:
            return 31
        if m <= 11:
            return 30
        return 30 if _is_leap(cal, y) else 29
    if m == 12:
        return 30 if _is_leap(cal, y) else 29
    return 30 if m % 2 == 1 else 29


def _to_jdn(cal, y, m, d):
    if cal == "gregorian":
        return _greg_to_jdn(y, m, d)
    if cal == "julian":
        return _julian_to_jdn(y, m, d)
    if cal == "jalali":
        return _jalali_to_jdn(y, m, d)
    return _islamic_to_jdn(y, m, d)


def _from_jdn(cal, jdn):
    if cal == "gregorian":
        return _jdn_to_greg(jdn)
    if cal == "julian":
        return _jdn_to_julian(jdn)
    if cal == "jalali":
        return _jdn_to_jalali(jdn)
    return _jdn_to_islamic(jdn)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "تاریخ و زمان"
    OPTS = ["From", "To"]
    ALIASES = {
        "gregorian": "gregorian", "میلادی": "gregorian",
        "jalali": "jalali", "persian": "jalali", "جلالی": "jalali",
        "شمسی": "jalali",
        "islamic": "islamic", "hijri": "islamic", "قمری": "islamic",
        "julian": "julian", "ژولینی": "julian",
    }

    def cal_name(opts, key, default):
        if key not in opts:
            return default
        t = H["text_of"](opts[key])
        if t is None or t.strip().lower() not in ALIASES:
            raise EvalError(f"calconvert: {key} یکی از gregorian و "
                            "jalali و islamic و julian است")
        return ALIASES[t.strip().lower()]

    def calconvert(it, a):
        if len(a) < 1:
            raise EvalError("calconvert: [out, info] = calconvert("
                            "'2024-03-20', 'From', 'gregorian', 'To', "
                            "'jalali')")
        opts = H["name_value"]("calconvert", list(a[1:]), OPTS)
        src = cal_name(opts, "From", "gregorian")
        dst = cal_name(opts, "To", "jalali")
        text = H["text_of"](a[0])
        if text is not None:
            parts = text.strip().split("-")
            if len(parts) != 3:
                raise EvalError("calconvert: تاریخ مانند "
                                "'2024-03-20' است")
            try:
                y, m, d = (int(p) for p in parts)
            except ValueError:
                raise EvalError("calconvert: تاریخ مانند "
                                "'2024-03-20' است") from None
        else:
            va = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
            if va.size != 3 or np.any(va != np.round(va)):
                raise EvalError("calconvert: تاریخ رشتهٔ 'YYYY-MM-DD' "
                                "یا بردار [سال ماه روز] است")
            y, m, d = (int(x) for x in va)
        if not 1 <= m <= 12:
            raise EvalError("calconvert: ماه میان 1 و 12 است")
        if src == "jalali" and not 1 <= y <= 3177:
            raise EvalError("calconvert: سال جلالی میان 1 و 3177 است")
        if src in ("gregorian", "julian") and not 1 <= y <= 9999:
            raise EvalError("calconvert: سال میان 1 و 9999 است")
        if src == "islamic" and not 1 <= y <= 9999:
            raise EvalError("calconvert: سال قمری میان 1 و 9999 است")
        mdays = _month_days(src, y, m)
        if not 1 <= d <= mdays:
            raise EvalError(f"calconvert: روز {d} در ماه {m} سال {y} "
                            f"این تقویم نیست (ماه {mdays} روز دارد)")
        jdn = _to_jdn(src, y, m, d)
        oy, om, od = _from_jdn(dst, jdn)
        fmt = lambda yy, mm, dd: "%04d-%02d-%02d" % (yy, mm, dd)
        out = fmt(oy, om, od)
        weekday_num = (jdn + 1) % 7 + 1  # 1 = Sunday, MATLAB style
        doy = jdn - _to_jdn(src, y, 1, 1) + 1
        year_days = _to_jdn(src, y + 1, 1, 1) - _to_jdn(src, y, 1, 1) \
            if not (src == "jalali" and y == 3177) else 365

        def num(val):
            return np.array([[float(val)]])

        fields = ["from", "to", "input", "output", "year", "month",
                  "day", "julianDayNumber", "weekday", "weekdayFa",
                  "dayOfYear", "daysInMonth", "daysInYear", "isLeap",
                  "gregorian", "jalali", "islamic", "julian"]
        row = {
            "from": src,
            "to": dst,
            "input": fmt(y, m, d),
            "output": out,
            "year": num(oy),
            "month": num(om),
            "day": num(od),
            "julianDayNumber": num(jdn),
            "weekday": num(weekday_num),
            "weekdayFa": _WEEKDAY_FA[weekday_num - 1],
            "dayOfYear": num(doy),
            "daysInMonth": num(mdays),
            "daysInYear": num(year_days),
            "isLeap": H["logical_scalar"](_is_leap(src, y)),
            "gregorian": fmt(*_from_jdn("gregorian", jdn)),
            "jalali": fmt(*_from_jdn("jalali", jdn)),
            "islamic": fmt(*_from_jdn("islamic", jdn)),
            "julian": fmt(*_from_jdn("julian", jdn)),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [out, info])

    return {"calconvert": (
        calconvert,
        "[out, info] = calconvert('2024-03-20', 'From', 'gregorian', "
        "'To', 'jalali')\n"
        "تبدیل تقویم‌های جهانی از راه شمارهٔ روز ژولیانی: میلادی، جلالی "
        "(الگوریتم حسابی بیرشک)، قمری جدولی و ژولینی، با نام فارسی "
        "پذیرفتنی (میلادی، شمسی، قمری). خروجی رشتهٔ تاریخ مقصد است و "
        "info هر چهار تقویم همان روز، روز هفته، روز سال، طول ماه و سال "
        "و کبیسه بودن را دارد. تاریخ ناموجود مانند ۳۰ اسفند سال عادی "
        "خطاست. ورودی بردار [سال ماه روز] هم می‌شود.\n"
        "مثال: [out, info] = calconvert('1403-01-01', 'From', "
        "'jalali', 'To', 'gregorian')",
        (-1, 2), CAT)}
