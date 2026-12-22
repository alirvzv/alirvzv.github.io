"""Phase 266: next run of a basic cron expression (cronnext).

Five fields: minute hour day-of-month month day-of-week.  Each field
accepts *, */step, a, a-b, a-b/step and comma lists; month and
weekday fields also accept JAN..DEC / SUN..SAT names (weekday 0 and 7
both mean Sunday).  When both day-of-month and day-of-week are
restricted, Vixie-cron OR semantics apply.  The result is the first
matching minute strictly after the given start, searched up to five
years ahead (so Feb-29 schedules resolve); impossible schedules such
as Feb 30 are an error.
"""
from datetime import datetime, timedelta

_MONTHS = {n: i + 1 for i, n in enumerate(
    "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
_WEEKDAYS = {n: i for i, n in enumerate(
    "SUN MON TUE WED THU FRI SAT".split())}
_FIELDS = [("دقیقه", 0, 59, None), ("ساعت", 0, 23, None),
           ("روز ماه", 1, 31, None), ("ماه", 1, 12, _MONTHS),
           ("روز هفته", 0, 7, _WEEKDAYS)]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def field_value(token, names, label):
        if names and token.upper() in names:
            return names[token.upper()]
        if not token.isdigit():
            raise EvalError(f"cronnext: مقدار نامعتبر '{token}' در "
                            f"میدان {label}")
        return int(token)

    def parse_field(spec, label, lo, hi, names):
        values = set()
        for part in spec.split(","):
            if not part:
                raise EvalError(f"cronnext: فهرست خالی در میدان {label}")
            base, slash, step_s = part.partition("/")
            step = 1
            if slash:
                if not step_s.isdigit() or int(step_s) < 1:
                    raise EvalError(f"cronnext: گام نامعتبر '{step_s}' "
                                    f"در میدان {label}")
                step = int(step_s)
            if base == "*":
                start, end = lo, hi
            elif "-" in base:
                a_s, _, b_s = base.partition("-")
                start = field_value(a_s, names, label)
                end = field_value(b_s, names, label)
            else:
                start = end = field_value(base, names, label)
                if slash:  # "a/step" means a..max step, as in Vixie cron
                    end = hi
            if start < lo or end > hi or start > end:
                raise EvalError(
                    f"cronnext: بازهٔ '{part}' بیرون از دامنهٔ میدان "
                    f"{label} ({lo} تا {hi}) است")
            values.update(range(start, end + 1, step))
        return values

    def parse_start(v):
        t = H["text_of"](v)
        if t is not None:
            for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S",
                        "%Y-%m-%d"):
                try:
                    return datetime.strptime(t.strip(), fmt)
                except ValueError:
                    continue
            raise EvalError("cronnext: زمان آغاز باید مانند "
                            "'2026-12-22 12:00' باشد")
        try:
            arr = H["as_array"](v)
        except EvalError:
            arr = None
        if isinstance(arr, np.ndarray) and arr.size in (5, 6):
            parts = [float(x) for x in arr.ravel()]
            if any(p != int(p) for p in parts):
                raise EvalError("cronnext: بردار زمان باید عدد صحیح "
                                "باشد: [سال ماه روز ساعت دقیقه]")
            try:
                return datetime(*[int(p) for p in parts])
            except ValueError:
                raise EvalError("cronnext: بردار زمان تاریخ معتبر "
                                "نیست") from None
        raise EvalError("cronnext: زمان آغاز رشتهٔ 'YYYY-MM-DD HH:MM' "
                        "یا بردار [سال ماه روز ساعت دقیقه] است")

    def cronnext(it, a):
        if len(a) != 2:
            raise EvalError("cronnext دو ورودی می‌خواهد: "
                            "[nxt, wait] = cronnext('0 9 * * MON', "
                            "'2026-12-22 12:00')")
        expr = H["text_of"](a[0])
        if expr is None:
            raise EvalError("cronnext: عبارت cron باید رشتهٔ متنی باشد")
        specs = expr.split()
        if len(specs) != 5:
            raise EvalError("cronnext: عبارت cron پنج میدان می‌خواهد: "
                            "دقیقه ساعت روز-ماه ماه روز-هفته")
        sets = [parse_field(spec, *_FIELDS[i])
                for i, spec in enumerate(specs)]
        minutes, hours, doms, months, dows = sets
        dows = {0 if d == 7 else d for d in dows}
        dom_restricted = specs[2] != "*"
        dow_restricted = specs[4] != "*"
        start = parse_start(a[1])
        # First candidate: the next whole minute strictly after start.
        cand = start.replace(second=0, microsecond=0) + timedelta(
            minutes=1)
        limit = cand + timedelta(days=366 * 5)
        while cand <= limit:
            # cron weekday: Sunday=0 .. Saturday=6.
            cron_dow = (cand.weekday() + 1) % 7
            dom_ok = cand.day in doms
            dow_ok = cron_dow in dows
            if dom_restricted and dow_restricted:
                day_ok = dom_ok or dow_ok
            else:
                day_ok = dom_ok and dow_ok
            if cand.minute in minutes and cand.hour in hours \
                    and cand.month in months and day_ok:
                wait = (cand - start.replace(second=0,
                                             microsecond=0)
                        ).total_seconds() / 60.0
                return multi_out(it, [cand.strftime("%Y-%m-%d %H:%M"),
                                      np.array([[wait]])])
            # Skip whole days/months that cannot match, else one minute.
            if cand.month not in months or not day_ok:
                cand = (cand + timedelta(days=1)).replace(hour=0,
                                                          minute=0)
            elif cand.hour not in hours:
                cand = (cand + timedelta(hours=1)).replace(minute=0)
            else:
                cand += timedelta(minutes=1)
        raise EvalError("cronnext: در پنج سال آینده هیچ اجرای منطبقی "
                        "نیست؛ عبارت احتمالاً ناممکن است (مانند 30 فوریه)")

    return {"cronnext": (
        cronnext,
        "[nxt, wait] = cronnext(expr, from)\n"
        "زمان اجرای بعدی عبارت cron پنج‌میدانی (دقیقه ساعت روز-ماه ماه "
        "روز-هفته) پس از زمان آغاز، با پشتیبانی از * و گام ‎*/n‎ و بازه و "
        "فهرست و نام ماه و روز هفته؛ وقتی هر دو میدان روز محدودند قاعدهٔ "
        "OR کرون کلاسیک اعمال می‌شود. خروجی دوم انتظار به دقیقه است.\n"
        "مثال: [nxt, wait] = cronnext('30 9 * * MON-FRI', '2026-12-22 12:00')",
        (2, 2), "تاریخ و زمان")}
