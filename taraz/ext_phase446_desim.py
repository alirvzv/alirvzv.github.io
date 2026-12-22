"""Phase 446: general discrete-event simulation engine (desim).

A job script drives an event calendar (heap): each row requests one
unit of a resource for a duration; jobs of the same entity run in row
order (entity precedence), each resource queue is FIFO by ready time.
Departures at a time instant are processed before new ready jobs at
the same instant, so a freed unit goes to the longest-waiting job.
"""
import heapq
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"desim: {what} باید ماتریس عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"desim: {what} ماتریس عددی ناتهی و "
                            "متناهی است")
        return a

    def desim(it, a):
        if len(a) != 2:
            raise EvalError("desim دو ورودی می‌خواهد: "
                            "[trace, info] = desim(events, capacities)")
        ev = mat(a[0], "events")
        cap = mat(a[1], "capacities")
        if ev.shape[1] != 4:
            raise EvalError("desim: events چهار ستون دارد: "
                            "[requestTime, entity, resource, duration]")
        if min(cap.shape) != 1:
            raise EvalError("desim: capacities بردار ظرفیت هر منبع است")
        cap = cap.ravel()
        n_res = len(cap)
        if np.any(cap < 1) or np.any(cap != np.floor(cap)):
            raise EvalError("desim: ظرفیت هر منبع عدد صحیح مثبت است")
        n = ev.shape[0]
        if n > 200000:
            raise EvalError("desim: بیشینهٔ 200000 کار پذیرفته می‌شود")
        req, ent, res, dur = ev[:, 0], ev[:, 1], ev[:, 2], ev[:, 3]
        if np.any(req < 0):
            raise EvalError("desim: زمان درخواست منفی نمی‌شود")
        if np.any(ent < 1) or np.any(ent != np.floor(ent)):
            raise EvalError("desim: شمارهٔ موجودیت عدد صحیح مثبت است")
        if np.any(res < 1) or np.any(res > n_res) \
                or np.any(res != np.floor(res)):
            raise EvalError("desim: شمارهٔ منبع میان 1 و شمار منابع است")
        if np.any(dur < 0):
            raise EvalError("desim: مدت نگه‌داری منبع منفی نمی‌شود")
        ent = ent.astype(int)
        res = (res - 1).astype(int)
        cap = cap.astype(int)

        # Next job of each entity, in row order (entity precedence).
        nxt = [-1] * n
        last = {}
        for j in range(n):
            if ent[j] in last:
                nxt[last[ent[j]]] = j
            last[ent[j]] = j
        has_prev = set(nxt) - {-1}
        first = [j for j in range(n) if j not in has_prev]

        ready = np.full(n, np.nan)
        start = np.full(n, np.nan)
        end = np.full(n, np.nan)
        avail = cap.copy()
        queues = [deque() for _ in range(n_res)]
        busy = np.zeros(n_res)
        max_q = np.zeros(n_res, dtype=int)
        heap = []          # (time, kind, seq, job); kind 0=end, 1=ready
        seq = 0
        for j in first:
            heapq.heappush(heap, (float(req[j]), 1, seq, j))
            seq += 1
        processed = 0

        def try_start(r, t):
            nonlocal seq
            while avail[r] > 0 and queues[r]:
                j = queues[r].popleft()
                avail[r] -= 1
                start[j] = t
                end[j] = t + dur[j]
                busy[r] += dur[j]
                heapq.heappush(heap, (float(end[j]), 0, seq, j))
                seq += 1

        while heap:
            t, kind, _, j = heapq.heappop(heap)
            processed += 1
            if kind == 1:                      # job becomes ready
                ready[j] = t
                r = res[j]
                queues[r].append(j)
                max_q[r] = max(max_q[r], len(queues[r]))
                try_start(r, t)
            else:                              # job releases resource
                r = res[j]
                avail[r] += 1
                k = nxt[j]
                if k >= 0:
                    heapq.heappush(
                        heap, (max(float(req[k]), t), 1, seq, k))
                    seq += 1
                try_start(r, t)

        wait = start - ready
        makespan = float(np.max(end)) if n else 0.0
        trace = np.column_stack([ent, res + 1, req, ready, start, end,
                                 wait])
        fields = ["makespan", "meanWait", "maxWait", "utilization",
                  "maxQueue", "eventsProcessed", "throughput",
                  "completed"]
        row = {
            "makespan": num(makespan),
            "meanWait": num(np.mean(wait)),
            "maxWait": num(np.max(wait)),
            "utilization": (busy / makespan / cap).reshape(1, -1)
            if makespan > 0 else np.zeros((1, n_res)),
            "maxQueue": max_q.reshape(1, -1).astype(float),
            "eventsProcessed": num(processed),
            "throughput": num(n / makespan) if makespan > 0
            else num(np.inf),
            "completed": num(n),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [trace, info])

    return {"desim": (
        desim,
        "[trace, info] = desim(events, capacities)\n"
        "موتور شبیه‌سازی رویداد گسسته با تقویم رویداد: هر سطر events "
        "یک کار است [زمان درخواست، شمارهٔ موجودیت، شمارهٔ منبع، مدت "
        "نگه‌داری] و capacities ظرفیت موازی هر منبع. کارهای یک موجودیت "
        "به ترتیب سطر و پشت سر هم اجرا می‌شوند و صف هر منبع FIFO بر "
        "پایهٔ زمان آماده‌شدن است؛ در یک لحظه، آزادشدن منبع پیش از "
        "آماده‌شدن کار تازه پردازش می‌شود. trace ستون‌های [موجودیت، "
        "منبع، درخواست، آماده، شروع، پایان، انتظار] را به ترتیب ورودی "
        "دارد و info دامنهٔ زمانی، انتظار میانگین و بیشینه، بهره‌وری و "
        "بیشینهٔ صف هر منبع، شمار رویداد پردازش‌شده و گذردهی را "
        "گزارش می‌کند.\n"
        "مثال: [tr, info] = desim([0 1 1 5; 1 2 1 3; 2 1 1 2], 1)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
