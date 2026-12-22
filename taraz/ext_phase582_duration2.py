"""Phase 582: duration2 -- duration decomposition + calendar math.

duration (core) is a fixed length.  duration2 adds: (1) exact
decomposition of a duration into sign/days/hours/minutes/seconds
with totals in every unit; (2) calendar arithmetic on a datetime --
add years/months with month-end clamping (31 Jan + 1 month = 28/29
Feb), add business days skipping weekends and a holiday list, and
snap to month start/end.  The report states what was applied.
"""
import calendar
import math
from datetime import date, datetime, timedelta


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "تاریخ و زمان"

    def num(x):
        return np.array([[float(x)]])

    def is_grid(v):
        return not isinstance(v, np.ndarray) and \
            hasattr(v, "data") and not isinstance(
            v, (CellArray, StringArray, StructArray)) and \
            all(isinstance(x, (int, float))
                for row in v.data for x in row)

    def to_dt(datenum):
        days = math.floor(datenum)
        d = date.fromordinal(days - 366)
        return datetime(d.year, d.month, d.day) + \
            timedelta(days=datenum - days)

    def to_datenum(dt):
        return dt.date().toordinal() + 366 + (
            dt.hour * 3600 + dt.minute * 60 + dt.second
            + dt.microsecond / 1e6) / 86400

    def add_months(dt, months):
        total = (dt.year * 12 + dt.month - 1) + months
        year, month = divmod(total, 12)
        month += 1
        day = min(dt.day, calendar.monthrange(year, month)[1])
        return dt.replace(year=year, month=month, day=day)

    def duration2(it, a):
        if not a or not is_grid(a[0]):
            raise EvalError("duration2 ورودی duration یا datetime "
                            "می‌خواهد: [out, info] = duration2(d) یا "
                            "duration2(dt, 'AddMonths', 1)")
        v = a[0]
        opts = H["name_value"]("duration2", list(a[1:]),
                               ["AddYears", "AddMonths", "AddDays",
                                "AddBusinessDays", "Holidays",
                                "SnapTo"])
        calendar_opts = [k for k in opts if k != "Holidays"]
        # duration inputs carry a unit; datetime inputs a format.
        is_duration = hasattr(v, "unit")
        if is_duration and calendar_opts:
            raise EvalError("duration2: حساب تقویمی روی datetime است؛ "
                            "duration طول ثابت است")
        if is_duration:
            rows = []
            for row in v.data:
                rows.append([float(x) for x in row])
            D = np.array(rows, dtype=float)          # days
            sign = np.sign(D)
            total_sec = np.round(np.abs(D) * 86400, 6)
            days = np.floor(total_sec / 86400)
            rem = total_sec - days * 86400
            hours = np.floor(rem / 3600)
            rem -= hours * 3600
            minutes = np.floor(rem / 60)
            seconds = rem - minutes * 60
            fields = ["sign", "days", "hours", "minutes", "seconds",
                      "totalDays", "totalHours", "totalMinutes",
                      "totalSeconds", "totalWeeks"]
            row = {"sign": sign, "days": days, "hours": hours,
                   "minutes": minutes, "seconds": seconds,
                   "totalDays": D, "totalHours": D * 24,
                   "totalMinutes": D * 1440,
                   "totalSeconds": D * 86400,
                   "totalWeeks": D / 7}
            return H["multi_out"](it, [StructArray(fields, [[row]]),
                                       v._spawn(rows)])
        # datetime calendar arithmetic
        def int_opt(name):
            if name not in opts:
                return 0
            try:
                x = float(H["scalar"](opts[name]))
            except EvalError:
                raise EvalError(f"duration2: {name} عدد صحیح است") \
                    from None
            if x != int(x):
                raise EvalError(f"duration2: {name} عدد صحیح است")
            return int(x)

        add_years = int_opt("AddYears")
        add_months_n = int_opt("AddMonths")
        add_days = int_opt("AddDays")
        add_bus = int_opt("AddBusinessDays")
        snap = None
        if "SnapTo" in opts:
            t = H["text_of"](opts["SnapTo"])
            if t is None or t.strip().lower() not in (
                    "monthstart", "monthend"):
                raise EvalError("duration2: SnapTo یکی از monthstart "
                                "و monthend است")
            snap = t.strip().lower()
        holidays = set()
        if "Holidays" in opts:
            hv = opts["Holidays"]
            if is_grid(hv):
                holidays = {math.floor(float(x))
                            for row in hv.data for x in row
                            if not (isinstance(x, float)
                                    and math.isnan(x))}
            elif isinstance(hv, (CellArray, StringArray)):
                for row in hv.data:
                    for x in row:
                        t = x if isinstance(x, str) else H["text_of"](x)
                        try:
                            d = date.fromisoformat(t.strip())
                        except (ValueError, AttributeError):
                            raise EvalError(
                                "duration2: Holidays تاریخ "
                                "'yyyy-mm-dd' یا datetime است") from None
                        holidays.add(d.toordinal() + 366)
            else:
                raise EvalError("duration2: Holidays سلول تاریخ یا "
                                "datetime است")
        out_rows = []
        for row in v.data:
            out_row = []
            for x in row:
                if isinstance(x, float) and math.isnan(x):
                    out_row.append(np.nan)
                    continue
                dt = to_dt(float(x))
                dt = add_months(dt, add_years * 12 + add_months_n)
                dt += timedelta(days=add_days)
                step = 1 if add_bus >= 0 else -1
                remaining = abs(add_bus)
                while remaining:
                    dt += timedelta(days=step)
                    if dt.weekday() < 5 and \
                            (dt.date().toordinal() + 366) \
                            not in holidays:
                        remaining -= 1
                if snap == "monthstart":
                    dt = dt.replace(day=1, hour=0, minute=0, second=0,
                                    microsecond=0)
                elif snap == "monthend":
                    last = calendar.monthrange(dt.year, dt.month)[1]
                    dt = dt.replace(day=last, hour=0, minute=0,
                                    second=0, microsecond=0)
                out_row.append(to_datenum(dt))
            out_rows.append(out_row)
        fields = ["addYears", "addMonths", "addDays",
                  "addBusinessDays", "holidayCount", "snapTo"]
        row = {"addYears": num(add_years),
               "addMonths": num(add_months_n),
               "addDays": num(add_days),
               "addBusinessDays": num(add_bus),
               "holidayCount": num(len(holidays)),
               "snapTo": snap or ""}
        return H["multi_out"](it, [v._spawn(out_rows),
                                   StructArray(fields, [[row]])])

    return {"duration2": (
        duration2,
        "[info, d] = duration2(d)  یا  [dt2, info] = duration2(dt, "
        "'AddMonths', 1)\n"
        "مدت و تقویم: روی duration تجزیهٔ دقیق علامت/روز/ساعت/دقیقه/"
        "ثانیه و مجموع در همهٔ واحدها؛ روی datetime حساب تقویمی با "
        "AddYears و AddMonths (با چسبیدن به پایان ماه: 31 ژانویه + یک "
        "ماه = 28 یا 29 فوریه)، AddDays، AddBusinessDays با گذر از "
        "آخرهفته و 'Holidays'، و SnapTo به آغاز یا پایان ماه.\n"
        "مثال: dt = datetime(2026,1,31); [dt2, info] = duration2(dt, "
        "'AddMonths', 1)",
        (-1, 2), CAT)}
