"""Phase 448: hospital patient flow with triage priorities.

Non-preemptive priority queue: class 1 is most urgent, FIFO inside a
class.  All events at one instant (completions, arrivals, patience
expiries) are applied before any new service starts, so a patient who
arrives exactly when a clinician frees competes by triage class, and
a patient whose patience expires at that instant leaves unserved.
"""
import heapq


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what, allow_inf=False):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"hospitalsim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0:
            raise EvalError(f"hospitalsim: {what} بردار عددی ناتهی است")
        a = a.ravel()
        if np.any(np.isnan(a)) or (not allow_inf
                                   and not np.all(np.isfinite(a))):
            raise EvalError(f"hospitalsim: {what} نباید NaN"
                            + ("" if allow_inf else " یا Inf")
                            + " داشته باشد")
        return a

    def hospitalsim(it, a):
        if not 4 <= len(a) <= 5:
            raise EvalError("hospitalsim چهار یا پنج ورودی می‌خواهد: "
                            "[trace, info] = hospitalsim(arrivals, "
                            "service, triage, clinicians, patience)")
        arr = vec(a[0], "arrivals")
        svc = vec(a[1], "service")
        tri = vec(a[2], "triage")
        n = len(arr)
        if len(svc) != n or len(tri) != n:
            raise EvalError("hospitalsim: arrivals و service و triage "
                            "هم‌طول‌اند")
        if np.any(arr < 0):
            raise EvalError("hospitalsim: زمان ورود منفی نمی‌شود")
        if np.any(svc <= 0):
            raise EvalError("hospitalsim: زمان درمان مثبت است")
        if np.any(tri < 1) or np.any(tri != np.floor(tri)):
            raise EvalError("hospitalsim: کلاس تریاژ عدد صحیح مثبت است؛ "
                            "1 فوری‌ترین است")
        clin = vec(a[3], "clinicians")
        if clin.size != 1 or clin[0] < 1 or clin[0] != int(clin[0]):
            raise EvalError("hospitalsim: clinicians عدد صحیح مثبت است")
        clin = int(clin[0])
        if len(a) == 5:
            pat = vec(a[4], "patience", allow_inf=True)
            if pat.size == 1:
                pat = np.full(n, pat[0])
            elif len(pat) != n:
                raise EvalError("hospitalsim: patience اسکالر یا "
                                "هم‌طول بیماران است")
        else:
            pat = np.full(n, np.inf)
        if np.any(pat <= 0):
            raise EvalError("hospitalsim: صبر بیمار مثبت یا Inf است")

        start = np.full(n, np.nan)
        end = np.full(n, np.nan)
        left = np.zeros(n)             # 1 = left without being seen
        heap = []                      # (time, kind, seq, patient)
        seq = 0
        for j in range(n):
            heapq.heappush(heap, (float(arr[j]), 1, seq, j))
            seq += 1
            if np.isfinite(pat[j]):
                heapq.heappush(heap, (float(arr[j] + pat[j]), 2,
                                      seq, j))
                seq += 1
        waiting = []                   # patient indices
        busy = 0
        busy_time = 0.0
        while heap:
            t = heap[0][0]
            batch = []
            while heap and heap[0][0] == t:
                batch.append(heapq.heappop(heap))
            for _, kind, _, j in batch:
                if kind == 0:          # treatment finished
                    busy -= 1
                elif kind == 1:        # arrival
                    waiting.append(j)
            for _, kind, _, j in batch:
                if kind == 2 and j in waiting:
                    waiting.remove(j)
                    left[j] = 1
                    end[j] = t
            while busy < clin and waiting:
                j = min(waiting,
                        key=lambda k: (tri[k], arr[k], k))
                waiting.remove(j)
                start[j] = t
                end[j] = t + svc[j]
                busy += 1
                busy_time += svc[j]
                heapq.heappush(heap, (float(end[j]), 0, seq, j))
                seq += 1

        served = left == 0
        wait = np.where(served, start - arr, pat)
        makespan = float(np.max(end))
        classes = np.unique(tri).astype(int)
        mean_by = []
        for c in classes:
            sel = served & (tri == c)
            mean_by.append(float(np.mean(wait[sel]))
                           if np.any(sel) else np.nan)
        trace = np.column_stack([arr, tri, start, end, wait, left])
        fields = ["served", "leftWithoutSeen", "leftRate",
                  "meanWait", "meanWaitByClass", "classes", "maxWait",
                  "utilization", "makespan", "throughput",
                  "meanSystemTime"]
        row = {
            "served": num(np.sum(served)),
            "leftWithoutSeen": num(np.sum(left)),
            "leftRate": num(np.mean(left)),
            "meanWait": num(np.mean(wait[served]))
            if np.any(served) else num(np.nan),
            "meanWaitByClass": np.array([mean_by]),
            "classes": classes.reshape(1, -1).astype(float),
            "maxWait": num(np.max(wait[served]))
            if np.any(served) else num(np.nan),
            "utilization": num(busy_time / (clin * makespan)),
            "makespan": num(makespan),
            "throughput": num(np.sum(served) / makespan),
            "meanSystemTime": num(np.mean(end[served] - arr[served]))
            if np.any(served) else num(np.nan),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [trace, info])

    return {"hospitalsim": (
        hospitalsim,
        "[trace, info] = hospitalsim(arrivals, service, triage, "
        "clinicians, patience)\n"
        "جریان بیمار با تریاژ: صف اولویت‌دار بی‌قطع خدمت؛ کلاس 1 "
        "فوری‌ترین است و درون کلاس FIFO برقرار است. patience بیشینهٔ "
        "انتظار پیش از ترک بیمارستان است (اسکالر یا بردار، پیش‌فرض "
        "Inf) و بیماری که صبرش در لحظهٔ آزادشدن درمانگر تمام شود "
        "ناخدمت‌گرفته می‌رود. trace ستون‌های [ورود، کلاس، شروع درمان، "
        "خروج، انتظار، ترک] را دارد (شروع بیمار ترک‌کرده NaN است) و "
        "info شمار درمان‌شده و ترک‌کرده، انتظار میانگین کلی و هر کلاس، "
        "بهره‌وری درمانگران و گذردهی را گزارش می‌کند.\n"
        "مثال: [tr, info] = hospitalsim([0 1 2], [5 5 1], [2 2 1], 1)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
