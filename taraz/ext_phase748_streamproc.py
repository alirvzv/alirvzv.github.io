"""Phase 748: event-time stream processing (streamproc).

Events arrive in the given (processing-time) order carrying event
timestamps; a watermark trails the largest event time seen by the
allowed lateness.  An event whose window has already closed under
the watermark is late and dropped (counted, never silently merged).
Windows are tumbling when slide == size and sliding otherwise; a
window is emitted once the watermark passes its end, and remaining
windows flush at end of stream.  Aggregation: sum/mean/count/min/
max over each window's accepted events.
"""
import math
from collections import defaultdict


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def rowvec(xs):
        return np.array([list(xs)], dtype=float) if xs else \
            np.empty((1, 0))

    def vec(v, what):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"streamproc: {what} بردار عددی است") \
                from None
        return [float(x) for x in arr.ravel(order="F")]

    def scalar(v, what):
        try:
            return float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"streamproc: {what} عدد اسکالر است") \
                from None

    AGGS = ("sum", "mean", "count", "min", "max")

    def streamproc(it, a):
        if len(a) not in (3, 4, 5, 6):
            raise EvalError("streamproc زمان رویداد، مقدار، اندازهٔ "
                            "پنجره، گام، تأخیر مجاز و تجمیع می‌خواهد: "
                            "out = streamproc([0 1 2 9], [1 2 3 4], "
                            "5, 5, 0, 'sum')")
        times = vec(a[0], "زمان رویدادها")
        vals = vec(a[1], "مقادیر")
        if not times or len(times) != len(vals):
            raise EvalError("streamproc: زمان و مقدار هم‌اندازه و "
                            "ناتهی‌اند")
        if len(times) > 100000:
            raise EvalError("streamproc: بیش از 100000 رویداد پذیرفته "
                            "نمی‌شود")
        if not all(math.isfinite(x) for x in times + vals):
            raise EvalError("streamproc: زمان و مقدار متناهی‌اند")
        size = scalar(a[2], "اندازهٔ پنجره")
        if size <= 0:
            raise EvalError("streamproc: اندازهٔ پنجره مثبت است")
        slide = scalar(a[3], "گام پنجره") if len(a) >= 4 else size
        if slide <= 0 or slide > size:
            raise EvalError("streamproc: گام پنجره میان صفر و اندازهٔ "
                            "پنجره است")
        lateness = scalar(a[4], "تأخیر مجاز") if len(a) >= 5 else 0.0
        if lateness < 0:
            raise EvalError("streamproc: تأخیر مجاز نامنفی است")
        agg = "sum"
        if len(a) == 6:
            t = H["text_of"](a[5])
            if t is None or t.strip().lower() not in AGGS:
                raise EvalError("streamproc: تجمیع یکی از 'sum' و "
                                "'mean' و 'count' و 'min' و 'max' است")
            agg = t.strip().lower()

        def windows_of(t):
            # Window starts are multiples of slide; [s, s+size).
            last = math.floor(t / slide) * slide
            starts = []
            s = last
            while s + size > t and s <= t:
                starts.append(s)
                s -= slide
                if len(starts) > 10000:
                    raise EvalError("streamproc: نسبت اندازه به گام "
                                    "بیش از حد بزرگ است")
            return starts

        buckets = defaultdict(list)
        emitted = {}          # start -> values snapshot at emission
        max_seen = -math.inf
        late = 0
        accepted = 0
        for t, v in zip(times, vals):
            watermark = max_seen - lateness \
                if max_seen > -math.inf else -math.inf
            starts = windows_of(t)
            open_starts = [s for s in starts
                           if s + size > watermark
                           and s not in emitted]
            if not open_starts:
                late += 1
            else:
                accepted += 1
                for s in open_starts:
                    buckets[s].append(v)
            if t > max_seen:
                max_seen = t
            watermark = max_seen - lateness
            for s in list(buckets):
                if s + size <= watermark:
                    emitted[s] = buckets.pop(s)
        for s, vs in buckets.items():
            emitted[s] = vs

        starts = sorted(emitted)

        def aggregate(vs):
            if agg == "sum":
                return sum(vs)
            if agg == "mean":
                return sum(vs) / len(vs)
            if agg == "count":
                return float(len(vs))
            if agg == "min":
                return min(vs)
            return max(vs)

        fields = ["windowStarts", "windowEnds", "values", "counts",
                  "aggregation", "windowSize", "slide",
                  "allowedLateness", "lateDropped", "accepted",
                  "finalWatermark", "windowKind"]
        row = {
            "windowStarts": rowvec(starts),
            "windowEnds": rowvec([s + size for s in starts]),
            "values": rowvec([aggregate(emitted[s]) for s in starts]),
            "counts": rowvec([len(emitted[s]) for s in starts]),
            "aggregation": agg,
            "windowSize": num(size),
            "slide": num(slide),
            "allowedLateness": num(lateness),
            "lateDropped": num(late),
            "accepted": num(accepted),
            "finalWatermark": num(max_seen - lateness),
            "windowKind": "tumbling" if slide == size else "sliding",
        }
        return StructArray(fields, [[row]])

    return {"streamproc": (
        streamproc,
        "out = streamproc(eventTimes, values, windowSize, slide, "
        "allowedLateness, aggregation)\n"
        "پردازش جریانی در زمان رویداد: واترمارک از بزرگ‌ترین زمان "
        "دیده‌شده به اندازهٔ تأخیر مجاز عقب می‌ماند و رویدادی که "
        "پنجره‌اش زیر واترمارک بسته شده باشد دیررس شمرده و کنار "
        "گذاشته می‌شود، نه آنکه خاموش ادغام شود. گام برابر اندازه، "
        "پنجرهٔ غلتانِ ناهمپوش (tumbling) و گام کوچک‌تر، پنجرهٔ لغزان "
        "(sliding) می‌سازد؛ تجمیع sum و mean و count و min و max "
        "است و خروجی آغاز و پایان و مقدار و شمار هر پنجره، شمار "
        "دیررس‌های افتاده و واترمارک پایانی را دارد.\n"
        "مثال: out = streamproc([0 1 2 7 3 12], [1 2 3 4 5 6], 5, "
        "5, 2, 'sum');",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
