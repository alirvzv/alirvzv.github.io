"""Phase 581: datetime2 -- timezone conversion for datetime arrays.

datetime (core) has no time zones.  datetime2 interprets the input
as wall-clock time in 'FromZone' and returns the same instant as
wall-clock time in 'ToZone', with real DST rules for Europe
(Berlin/Paris/London), North America (New York/Chicago/Los Angeles)
and Sydney, fixed offsets for Tehran/Dubai/Kabul/Karachi/Kolkata/
Tokyo/UTC, and explicit 'UTC+3:30' offsets.  The report carries the
offsets and DST flags actually applied, day-of-year and ISO week.
"""
import math
import re
from datetime import date, datetime, timedelta

# zone -> (std offset hours, dst offset hours or None, rule)
ZONES = {
    "utc": (0.0, None, None),
    "asia/tehran": (3.5, None, None),
    "asia/dubai": (4.0, None, None),
    "asia/kabul": (4.5, None, None),
    "asia/karachi": (5.0, None, None),
    "asia/kolkata": (5.5, None, None),
    "asia/tokyo": (9.0, None, None),
    "europe/berlin": (1.0, 2.0, "eu"),
    "europe/paris": (1.0, 2.0, "eu"),
    "europe/london": (0.0, 1.0, "eu"),
    "america/new_york": (-5.0, -4.0, "us"),
    "america/chicago": (-6.0, -5.0, "us"),
    "america/los_angeles": (-8.0, -7.0, "us"),
    "australia/sydney": (10.0, 11.0, "au"),
}


def _nth_weekday(year, month, weekday, nth):
    """Date of nth weekday (Mon=0) of month; nth=-1 means last."""
    if nth == -1:
        d = date(year + (month == 12), month % 12 + 1, 1) - \
            timedelta(days=1)
        return d - timedelta(days=(d.weekday() - weekday) % 7)
    d = date(year, month, 1)
    return d + timedelta(days=(weekday - d.weekday()) % 7
                         + 7 * (nth - 1))


def _offset_at_utc(zone, utc_dt):
    """(offset hours, is_dst) of zone at a UTC instant."""
    std, dst, rule = ZONES[zone]
    if dst is None:
        return std, False
    y = utc_dt.year
    if rule == "eu":
        start = datetime.combine(_nth_weekday(y, 3, 6, -1),
                                 datetime.min.time()) + \
            timedelta(hours=1)
        end = datetime.combine(_nth_weekday(y, 10, 6, -1),
                               datetime.min.time()) + timedelta(hours=1)
        is_dst = start <= utc_dt < end
    elif rule == "us":
        start = datetime.combine(_nth_weekday(y, 3, 6, 2),
                                 datetime.min.time()) + \
            timedelta(hours=2 - std)
        end = datetime.combine(_nth_weekday(y, 11, 6, 1),
                               datetime.min.time()) + \
            timedelta(hours=2 - dst)
        is_dst = start <= utc_dt < end
    else:                                            # au (southern)
        start = datetime.combine(_nth_weekday(y, 10, 6, 1),
                                 datetime.min.time()) + \
            timedelta(hours=2 - std)
        end = datetime.combine(_nth_weekday(y, 4, 6, 1),
                               datetime.min.time()) + \
            timedelta(hours=3 - dst)
        is_dst = utc_dt >= start or utc_dt < end
    return (dst, True) if is_dst else (std, False)


def _parse_zone(text, EvalError):
    t = text.strip()
    m = re.match(r"^(?:UTC)?([+-])(\d{1,2})(?::(\d{2}))?$", t, re.I)
    if m and t.lower() != "utc":
        sign = 1 if m.group(1) == "+" else -1
        off = sign * (int(m.group(2)) + int(m.group(3) or 0) / 60)
        if not -12 <= off <= 14:
            raise EvalError("datetime2: اختلاف ساعت میان ‎-12‎ و 14 است")
        key = f"fixed{off:+.4f}"
        ZONES.setdefault(key, (off, None, None))
        return key
    key = t.lower()
    if key not in ZONES:
        raise EvalError("datetime2: منطقهٔ زمانی ناشناخته '" + text +
                        "'؛ نمونه‌ها: Asia/Tehran و Europe/Berlin و "
                        "America/New_York و UTC و UTC+3:30")
    return key


def _to_dt(datenum):
    days = math.floor(datenum)
    frac = datenum - days
    d = date.fromordinal(days - 366)
    return datetime(d.year, d.month, d.day) + timedelta(days=frac)


def _to_datenum(dt):
    return dt.date().toordinal() + 366 + (
        dt.hour * 3600 + dt.minute * 60 + dt.second
        + dt.microsecond / 1e6) / 86400


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CAT = "تاریخ و زمان"

    def num(x):
        return np.array([[float(x)]])

    def datetime2(it, a):
        if not a or isinstance(a[0], np.ndarray) or \
                not hasattr(a[0], "data") or \
                isinstance(a[0], (H["CellArray"], H["StringArray"],
                                  StructArray)):
            raise EvalError("datetime2 ورودی datetime می‌خواهد: "
                            "[dt2, info] = datetime2(dt, 'FromZone', "
                            "'UTC', 'ToZone', 'Asia/Tehran')")
        dt = a[0]
        if any(not isinstance(v, (int, float))
               for row in dt.data for v in row):
            raise EvalError("datetime2: ورودی datetime باشد")
        opts = H["name_value"]("datetime2", list(a[1:]),
                               ["FromZone", "ToZone"])
        from_zone = "utc"
        to_zone = "asia/tehran"
        for key, attr in (("FromZone", "from"), ("ToZone", "to")):
            if key in opts:
                t = H["text_of"](opts[key])
                if t is None:
                    raise EvalError(f"datetime2: {key} نام منطقه است")
                if attr == "from":
                    from_zone = _parse_zone(t, EvalError)
                else:
                    to_zone = _parse_zone(t, EvalError)
        rows_out, off_from, off_to, dst_to, dst_from, doy, week, weekend = \
            [], [], [], [], [], [], [], []
        for row in dt.data:
            r_out, r_of, r_ot, r_dst, r_dstf, r_doy, r_wk, r_we = \
                [], [], [], [], [], [], [], []
            for v in row:
                if isinstance(v, float) and math.isnan(v):
                    r_out.append(np.nan)
                    r_of.append(np.nan)
                    r_ot.append(np.nan)
                    r_dst.append(False)
                    r_dstf.append(False)
                    r_doy.append(np.nan)
                    r_wk.append(np.nan)
                    r_we.append(False)
                    continue
                wall = _to_dt(float(v))
                # wall in from_zone -> UTC (iterate offset twice)
                off_f, _ = _offset_at_utc(from_zone, wall)
                utc = wall - timedelta(hours=off_f)
                off_f, dst_f = _offset_at_utc(from_zone, utc)
                utc = wall - timedelta(hours=off_f)
                off_t, is_dst = _offset_at_utc(to_zone, utc)
                shifted = utc + timedelta(hours=off_t)
                r_out.append(_to_datenum(shifted))
                r_of.append(off_f)
                r_ot.append(off_t)
                r_dst.append(is_dst)
                r_dstf.append(dst_f)
                r_doy.append(shifted.timetuple().tm_yday)
                r_wk.append(shifted.date().isocalendar()[1])
                r_we.append(shifted.weekday() >= 5)
            rows_out.append(r_out)
            off_from.append(r_of)
            off_to.append(r_ot)
            dst_to.append(r_dst)
            dst_from.append(r_dstf)
            doy.append(r_doy)
            week.append(r_wk)
            weekend.append(r_we)
        out = dt._spawn(rows_out)
        fields = ["fromZone", "toZone", "fromOffsetHours",
                  "toOffsetHours", "isDST", "fromIsDST", "dayOfYear", "isoWeek",
                  "isWeekend"]
        row = {"fromZone": from_zone, "toZone": to_zone,
               "fromOffsetHours": np.array(off_from, dtype=float),
               "toOffsetHours": np.array(off_to, dtype=float),
               "isDST": np.array(dst_to, dtype=bool),
               "fromIsDST": np.array(dst_from, dtype=bool),
               "dayOfYear": np.array(doy, dtype=float),
               "isoWeek": np.array(week, dtype=float),
               "isWeekend": np.array(weekend, dtype=bool)}
        return H["multi_out"](it, [out, StructArray(fields, [[row]])])

    return {"datetime2": (
        datetime2,
        "[dt2, info] = datetime2(dt, 'FromZone', 'UTC', 'ToZone', "
        "'Asia/Tehran')\n"
        "تبدیل منطقهٔ زمانی: dt ساعت دیواری FromZone است و dt2 همان "
        "لحظه به ساعت دیواری ToZone؛ قواعد ساعت تابستانی اروپا و "
        "آمریکای شمالی و سیدنی واقعی اعمال می‌شود و تهران و دبی و کابل "
        "و کراچی و کلکته و توکیو و UTC و اختلاف صریح مانند 'UTC+3:30' "
        "ثابت‌اند. info اختلاف ساعت و پرچم DST و روز سال و هفتهٔ ISO "
        "را می‌دهد و NaT گمشده می‌ماند.\n"
        "مثال: dt = datetime(2026,6,21,12,0,0); [dt2, info] = "
        "datetime2(dt, 'FromZone', 'Europe/Berlin', 'ToZone', "
        "'Asia/Tehran')",
        (-1, 2), CAT)}
