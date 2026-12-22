"""Phase 364: business-day counting and date fractions.

busday/isbusday/busdate exist (207); this adds busdaycount (signed
count of business days in (start, end]), eomdate (last day of month
as datenum) and yearfrac (30/360, actual/actual, actual/360,
actual/365). Dates are datenums or ISO 'yyyy-mm-dd' strings; the
business week is Monday-Friday plus an optional holiday list.
"""
import calendar
from datetime import date, timedelta


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def to_date(v, name):
        t = H["text_of"](v)
        if t is not None:
            try:
                y, m, d = (int(p) for p in t.strip().split("-"))
                return date(y, m, d)
            except (ValueError, TypeError):
                raise EvalError(f"{name}: تاریخ رشته‌ای باید "
                                "'yyyy-mm-dd' باشد") from None
        try:
            n = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"{name}: تاریخ باید datenum یا رشتهٔ "
                            "'yyyy-mm-dd' باشد") from None
        if n != int(n) or not 367 <= n <= date.max.toordinal() + 366:
            raise EvalError(f"{name}: datenum نامعتبر است")
        return date.fromordinal(int(n) - 366)  # datenum = ordinal + 366

    def holidays(a, name):
        out = set()
        if a is None:
            return out
        t = H["text_of"](a)
        if t is not None:
            return {to_date(t, name)}
        if isinstance(a, H["CellArray"]):
            for row in a.data:
                for cell in row:
                    out.add(to_date(cell, name))
            return out
        try:
            arr = np.asarray(H["as_array"](a), dtype=float).ravel()
        except Exception:
            raise EvalError(f"{name}: holidays باید بردار datenum یا "
                            "سلول رشته‌های تاریخ باشد") from None
        for n in arr:
            out.add(to_date(np.array([[n]]), name))
        return out

    def is_bus(d, hol):
        return d.weekday() < 5 and d not in hol

    def busdaycount(it, a):
        if len(a) not in (2, 3):
            raise EvalError("busdaycount دو یا سه ورودی می‌خواهد: "
                            "n = busdaycount(start, end, holidays)")
        d1 = to_date(a[0], "busdaycount")
        d2 = to_date(a[1], "busdaycount")
        hol = holidays(a[2] if len(a) == 3 else None, "busdaycount")
        if d2 < d1:
            sign, d1, d2 = -1, d2, d1
        else:
            sign = 1
        span = (d2 - d1).days
        weeks, rem = divmod(span, 7)
        count = weeks * 5
        d = d1 + timedelta(weeks=weeks)
        for _ in range(rem):
            d += timedelta(days=1)
            if d.weekday() < 5:
                count += 1
        count -= sum(1 for h in hol
                     if d1 < h <= d2 and h.weekday() < 5)
        return np.array([[float(sign * count)]])

    def eomdate(it, a):
        if len(a) != 2:
            raise EvalError("eomdate دو ورودی می‌خواهد: "
                            "d = eomdate(year, month)")
        try:
            y = float(H["scalar"](a[0]))
            m = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError("eomdate: سال و ماه باید عدد اسکالر باشند") \
                from None
        if y != int(y) or not 1 <= y <= 9999:
            raise EvalError("eomdate: سال میان 1 و 9999 است")
        if m != int(m) or not 1 <= m <= 12:
            raise EvalError("eomdate: ماه میان 1 و 12 است")
        last = calendar.monthrange(int(y), int(m))[1]
        return np.array([[float(date(int(y), int(m), last).toordinal() + 366)]])

    def yearfrac(it, a):
        if len(a) not in (2, 3):
            raise EvalError("yearfrac دو یا سه ورودی می‌خواهد: "
                            "f = yearfrac(start, end, basis)")
        d1 = to_date(a[0], "yearfrac")
        d2 = to_date(a[1], "yearfrac")
        basis = 0
        if len(a) == 3:
            try:
                b = float(H["scalar"](a[2]))
            except EvalError:
                raise EvalError("yearfrac: basis باید 0 تا 3 باشد") \
                    from None
            if b != int(b) or not 0 <= b <= 3:
                raise EvalError("yearfrac: basis باید 0 تا 3 باشد")
            basis = int(b)
        days = (d2 - d1).days
        if basis == 2:
            f = days / 360.0
        elif basis == 3:
            f = days / 365.0
        elif basis == 1:  # actual/actual: split at year boundaries
            if d2 < d1:
                d1, d2, sign = d2, d1, -1
            else:
                sign = 1
            f, cur = 0.0, d1
            while cur < d2:
                nxt = min(date(cur.year + 1, 1, 1), d2)
                f += (nxt - cur).days / (366 if calendar.isleap(cur.year)
                                         else 365)
                cur = nxt
            f *= sign
        else:  # 0: US 30/360
            y1, m1, dd1 = d1.year, d1.month, d1.day
            y2, m2, dd2 = d2.year, d2.month, d2.day
            if dd1 == 31:
                dd1 = 30
            if dd2 == 31 and dd1 >= 30:
                dd2 = 30
            f = ((y2 - y1) * 360 + (m2 - m1) * 30 + (dd2 - dd1)) / 360.0
        return np.array([[float(f)]])

    cat = "تاریخ و زمان"
    return {
        "busdaycount": (busdaycount,
                        "n = busdaycount(start, end, holidays)\n"
                        "شمار روزهای کاری در بازهٔ (start, end]؛ اگر end "
                        "پیش از start باشد نتیجه منفی است، چنان‌که "
                        "busday(start, n) به end می‌رسد هرگاه end روز کاری "
                        "باشد. holidays اختیاری است.\n"
                        "مثال: n = busdaycount('2024-01-01', '2024-01-31')",
                        (-1, 1), cat),
        "eomdate": (eomdate,
                    "d = eomdate(year, month)\n"
                    "datenum واپسین روز ماه داده‌شده (سال کبیسه لحاظ "
                    "می‌شود).\n"
                    "مثال: d = eomdate(2024, 2)",
                    (2, 1), cat),
        "yearfrac": (yearfrac,
                     "f = yearfrac(start, end, basis)\n"
                     "کسر سال میان دو تاریخ: basis=0 روش 30/360 آمریکایی "
                     "(پیش‌فرض)، 1 واقعی/واقعی، 2 واقعی/360 و 3 واقعی/365.\n"
                     "مثال: f = yearfrac('2024-01-01', '2024-07-01', 3)",
                     (-1, 1), cat),
    }
