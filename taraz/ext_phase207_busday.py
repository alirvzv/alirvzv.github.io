"""Phase 207: business-day calendar (busday/busdate/isbusday)."""
import datetime as _dt


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CellArray = H["CellArray"]
    # MATLAB datenum = proleptic Gregorian ordinal + 366.
    _OFFSET = 366

    def _parse_iso(text, fname):
        try:
            d = _dt.date.fromisoformat(text.strip())
        except ValueError:
            raise EvalError(
                f"{fname}: تاریخ رشته‌ای باید به صورت 'yyyy-mm-dd' باشد: "
                f"{text!r}") from None
        return d.toordinal() + _OFFSET

    def _dates(v, fname, what="تاریخ"):
        t = H["text_of"](v)
        if t is not None:
            return np.array([[_parse_iso(t, fname)]], dtype=float)
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or np.iscomplexobj(a) \
                or a.ndim != 2 or a.size == 0:
            raise EvalError(
                f"{fname}: {what} عدد datenum یا رشتهٔ 'yyyy-mm-dd' است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{fname}: {what} نباید NaN یا Inf باشد")
        # A fractional datenum keeps its calendar day.
        return np.floor(a)

    def _holidays(args, idx, fname):
        if len(args) <= idx:
            return set()
        v = args[idx]
        if isinstance(v, CellArray):
            days = set()
            for item in v.flat_column_major():
                t = H["text_of"](item)
                if t is None:
                    raise EvalError(
                        f"{fname}: تعطیلات سلولی باید رشتهٔ تاریخ باشند")
                days.add(_parse_iso(t, fname))
            return days
        return set(int(x) for x in _dates(v, fname, "تعطیلات").ravel())

    def _is_bus(datenum, holidays):
        # datenum 1 = Monday 1 Jan year 0 proleptic; weekday from ordinal:
        # ordinal 1 (1 Jan year 1) was a Monday.
        weekday = (int(datenum) - _OFFSET - 1) % 7  # 0=Mon .. 6=Sun
        return weekday < 5 and int(datenum) not in holidays

    def _roll(datenum, step, holidays):
        d = int(datenum)
        while not _is_bus(d, holidays):
            d += step
        return d

    def _shift(datenum, offset, holidays):
        d = int(datenum)
        if offset == 0:
            return _roll(d, 1, holidays)
        step = 1 if offset > 0 else -1
        remaining = abs(offset)
        while remaining:
            d += step
            if _is_bus(d, holidays):
                remaining -= 1
        return d

    def isbusday(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "isbusday یک یا دو ورودی می‌خواهد: "
                "tf = isbusday(dates, holidays)")
        dates = _dates(a[0], "isbusday")
        holidays = _holidays(a, 1, "isbusday")
        out = np.array([_is_bus(d, holidays) for d in dates.ravel()],
                       dtype=bool).reshape(dates.shape)
        return out

    def busday(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "busday دو یا سه ورودی می‌خواهد: "
                "d = busday(date, offset, holidays)")
        dates = _dates(a[0], "busday")
        off = H["as_array"](a[1])
        if not isinstance(off, np.ndarray) or np.iscomplexobj(off):
            raise EvalError("busday: offset شمار روزهای کاری و صحیح است")
        off = np.asarray(off, dtype=float)
        if not np.all(np.isfinite(off)) \
                or not np.all(off == np.round(off)):
            raise EvalError("busday: offset باید عدد صحیح باشد")
        try:
            dates_b, off_b = np.broadcast_arrays(dates, off)
        except ValueError:
            raise EvalError(
                "busday: ابعاد date و offset با هم نمی‌خواند") from None
        holidays = _holidays(a, 2, "busday")
        out = np.array([_shift(d, int(o), holidays)
                        for d, o in zip(dates_b.ravel(), off_b.ravel())],
                       dtype=float).reshape(dates_b.shape)
        return out

    def busdate(it, a):
        if not 1 <= len(a) <= 3:
            raise EvalError(
                "busdate یک تا سه ورودی می‌خواهد: "
                "d = busdate(date, 'follow', holidays)")
        dates = _dates(a[0], "busdate")
        convention = "follow"
        if len(a) >= 2:
            convention = H["text_of"](a[1])
            if convention is None:
                raise EvalError("busdate: قرارداد رشته است")
            convention = convention.strip().lower().replace("-", "") \
                .replace("_", "").replace(" ", "")
            aliases = {"following": "follow", "preceding": "precede",
                       "modifiedfollowing": "modifiedfollow",
                       "modifiedpreceding": "modifiedprecede"}
            convention = aliases.get(convention, convention)
            if convention not in ("follow", "precede", "modifiedfollow",
                                  "modifiedprecede"):
                raise EvalError(
                    "busdate: قرارداد یکی از 'follow' و 'precede' و "
                    "'modifiedfollow' و 'modifiedprecede' است")
        holidays = _holidays(a, 2, "busdate")

        def month_of(d):
            date = _dt.date.fromordinal(int(d) - _OFFSET)
            return date.year, date.month

        def adjust(d):
            d = int(d)
            if _is_bus(d, holidays):
                return d
            if convention == "follow":
                return _roll(d, 1, holidays)
            if convention == "precede":
                return _roll(d, -1, holidays)
            if convention == "modifiedfollow":
                fwd = _roll(d, 1, holidays)
                return fwd if month_of(fwd) == month_of(d) \
                    else _roll(d, -1, holidays)
            back = _roll(d, -1, holidays)
            return back if month_of(back) == month_of(d) \
                else _roll(d, 1, holidays)

        return np.array([adjust(d) for d in dates.ravel()],
                        dtype=float).reshape(dates.shape)

    cat = "تاریخ و زمان"
    note = ("روز کاری دوشنبه تا جمعه است (شنبه و یکشنبه تعطیل) و holidays "
            "فهرست اختیاری datenum یا سلول رشته‌های 'yyyy-mm-dd' است؛ "
            "تاریخ ورودی datenum یا رشتهٔ ISO و خروجی datenum است.")
    return {
        "isbusday": (isbusday,
                     "tf = isbusday(dates, holidays)\n"
                     "آیا هر تاریخ روز کاری است؟ " + note + "\n"
                     "مثال: tf = isbusday(datenum(2024, 1, 6));",
                     (-1, 1), cat),
        "busday": (busday,
                   "d = busday(date, offset, holidays)\n"
                   "جابه‌جایی تاریخ به اندازهٔ offset روز کاری (مثبت جلو، منفی "
                   "عقب)؛ offset صفر تاریخ را به روز کاری بعدی می‌غلتاند اگر "
                   "خودش روز کاری نباشد. " + note + "\n"
                   "مثال: d = busday(datenum(2024, 1, 5), 1);",
                   (-1, 1), cat),
        "busdate": (busdate,
                    "d = busdate(date, 'follow', holidays)\n"
                    "تعدیل تاریخ به روز کاری با قرارداد follow (بعدی)، precede "
                    "(قبلی)، modifiedfollow و modifiedprecede (همان جهت مگر آنکه "
                    "ماه عوض شود). " + note + "\n"
                    "مثال: d = busdate(datenum(2024, 1, 6), 'follow');",
                    (-1, 1), cat),
    }
