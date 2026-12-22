"""Phase 756: vector clocks and causality (vectorclock).

An event script over n processes: 'p:local', 'p:send:q' and
'p:recv:q' (receive the oldest undelivered message q sent to p).
Each event ticks its process clock; a receive first merges the
message timestamp componentwise-max, then ticks.  The result holds
every event's vector clock, the happens-before relation between
all event pairs (a -> b iff clock(a) <= clock(b) componentwise
and a != b), and the concurrent pairs, which are exactly the
pairs no causal order constrains.
"""
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def events_of(v):
        if isinstance(v, CellArray):
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))] if v.data else []
            out = []
            for it in items:
                t = H["text_of"](it)
                if t is None:
                    raise EvalError("vectorclock: هر رویداد رشته است")
                out.append(t.strip().lower())
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t.strip().lower()]
        raise EvalError("vectorclock: رویدادها آرایهٔ سلولی رشته‌ها "
                        "هستند: {'1:send:2', '2:recv:1'}")

    def vectorclock(it, a):
        if len(a) != 2:
            raise EvalError("vectorclock شمار فرایند و رویدادها "
                            "می‌خواهد: out = vectorclock(2, "
                            "{'1:local', '1:send:2', '2:recv:1'})")
        try:
            nv = float(H["scalar"](a[0]))
        except EvalError:
            raise EvalError("vectorclock: شمار فرایند عدد صحیح است") \
                from None
        if nv != int(nv) or not 1 <= nv <= 64:
            raise EvalError("vectorclock: شمار فرایند میان 1 و 64 "
                            "است")
        n = int(nv)
        events = events_of(a[1])
        if not events:
            raise EvalError("vectorclock: دست‌کم یک رویداد لازم است")
        if len(events) > 10000:
            raise EvalError("vectorclock: بیش از 10000 رویداد پذیرفته "
                            "نمی‌شود")

        clocks = [[0] * n for _ in range(n)]
        # Undelivered messages: (sender, receiver) -> queue of stamps
        in_flight = {}
        event_clocks = []
        event_process = []
        for ev in events:
            m = re.fullmatch(r"(\d+):(local|send|recv)(?::(\d+))?",
                             ev)
            if not m:
                raise EvalError(f"vectorclock: رویداد ناشناخته "
                                f"'{ev}'؛ صورت درست '1:local' یا "
                                "'1:send:2' یا '2:recv:1' است")
            p = int(m.group(1))
            kind = m.group(2)
            q = int(m.group(3)) if m.group(3) else None
            if not 1 <= p <= n:
                raise EvalError("vectorclock: شمارهٔ فرایند بیرون از "
                                "بازه است")
            if kind == "local":
                if q is not None:
                    raise EvalError("vectorclock: رویداد local "
                                    "فرایند دوم نمی‌گیرد")
            else:
                if q is None or not 1 <= q <= n or q == p:
                    raise EvalError("vectorclock: send و recv "
                                    "فرایند دوم متمایز و در بازه "
                                    "می‌خواهند")
            if kind == "recv":
                queue = in_flight.get((q, p), [])
                if not queue:
                    raise EvalError(
                        f"vectorclock: پیامی از {q} به {p} در راه "
                        "نیست تا دریافت شود")
                stamp = queue.pop(0)
                clocks[p - 1] = [max(x, y) for x, y in
                                 zip(clocks[p - 1], stamp)]
            clocks[p - 1][p - 1] += 1
            if kind == "send":
                in_flight.setdefault((p, q), []).append(
                    list(clocks[p - 1]))
            event_clocks.append(list(clocks[p - 1]))
            event_process.append(p)

        e = len(events)
        hb = np.zeros((e, e), dtype=bool)
        for i in range(e):
            for j in range(e):
                if i != j and all(x <= y for x, y in
                                  zip(event_clocks[i],
                                      event_clocks[j])):
                    hb[i, j] = True
        concurrent_pairs = []
        for i in range(e):
            for j in range(i + 1, e):
                if not hb[i, j] and not hb[j, i]:
                    concurrent_pairs.append((i + 1, j + 1))
        fields = ["clocks", "eventProcess", "events",
                  "happensBefore", "concurrentCount",
                  "concurrentPairs", "finalClocks", "undelivered"]
        row = {
            "clocks": np.array(event_clocks, dtype=float),
            "eventProcess": np.array([event_process], dtype=float),
            "events": CellArray([[ev for ev in events]]),
            "happensBefore": hb,
            "concurrentCount": num(len(concurrent_pairs)),
            "concurrentPairs": np.array(concurrent_pairs,
                                        dtype=float)
            if concurrent_pairs else np.empty((0, 2)),
            "finalClocks": np.array(clocks, dtype=float),
            "undelivered": num(sum(len(q)
                                   for q in in_flight.values())),
        }
        return StructArray(fields, [[row]])

    return {"vectorclock": (
        vectorclock,
        "out = vectorclock(nProcesses, events)\n"
        "ساعت برداری و علیت: هر رویداد 'p:local' یا 'p:send:q' یا "
        "'p:recv:q' ساعت فرایندش را می‌افزاید و دریافت، نخست مهر "
        "پیام را مؤلفه‌به‌مؤلفه بیشینه می‌گیرد. خروجی ساعت برداری "
        "هر رویداد، رابطهٔ پیش‌افتادگی علّی (happens-before) میان "
        "همهٔ جفت‌ها و جفت‌های هم‌رو (concurrent) را دارد؛ هم‌رو "
        "دقیقاً جفتی است که هیچ ترتیب علّی آن را مقید نمی‌کند.\n"
        "مثال: out = vectorclock(2, {'1:local', '2:local', "
        "'1:send:2', '2:recv:1', '2:local'});",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
