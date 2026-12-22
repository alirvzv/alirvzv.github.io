"""Phase 823: time-dependent shortest path (earliest arrival)
with piecewise-linear travel-time functions on a common time
grid.  FIFO is validated on the grid (arrival time nondecreasing
in departure time for every edge), which makes a Dijkstra-like
label-setting algorithm exact: leaving later can never arrive
earlier, so waiting is never useful.
"""
import heapq


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def tdshortest(it, a):
        if len(a) != 6:
            raise EvalError(
                "tdshortest شش ورودی می‌خواهد: "
                "[path, arrival, info] = tdshortest(edges, times, "
                "TT, source, target, depart)")
        try:
            edges = np.asarray(H["as_array"](a[0]), dtype=float)
            times = np.asarray(H["as_array"](a[1]),
                               dtype=float).ravel()
            tt = np.asarray(H["as_array"](a[2]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "tdshortest: edges و times و TT عددی‌اند") from None
        if edges.ndim != 2 or edges.shape[1] != 2 \
                or edges.shape[0] == 0:
            raise EvalError(
                "tdshortest: edges ماتریس m×2 از [مبدأ مقصد] "
                "یال‌های جهت‌دار است")
        if times.size < 2 or np.any(np.diff(times) <= 0) \
                or not np.all(np.isfinite(times)):
            raise EvalError(
                "tdshortest: times بردار زمان‌های صعودی شبکهٔ "
                "زمانی است (دست‌کم دو نقطه)")
        if tt.shape != (edges.shape[0], times.size):
            raise EvalError(
                "tdshortest: TT ماتریس m×k است؛ TT(e,t) زمان "
                "سفر یال e با حرکت در times(t)")
        if not np.all(np.isfinite(tt)) or np.any(tt < 0):
            raise EvalError(
                "tdshortest: زمان سفر نامنفی و متناهی است")
        if np.any(edges != np.round(edges)) or np.any(edges < 1):
            raise EvalError(
                "tdshortest: شمارهٔ گره‌ها عدد صحیح مثبت است")
        n = int(np.max(edges))
        nodes = []
        for name, v in (("source", a[3]), ("target", a[4])):
            try:
                x = float(H["scalar"](v))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    f"tdshortest: {name} شمارهٔ گره است") from None
            if x != int(x) or not 1 <= x <= n:
                raise EvalError(
                    f"tdshortest: {name} گرهی میان ۱ و {n} است")
            nodes.append(int(x) - 1)
        source, target = nodes
        try:
            depart = float(H["scalar"](a[5]))
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "tdshortest: depart زمان حرکت است") from None
        if not np.isfinite(depart):
            raise EvalError("tdshortest: depart متناهی است")
        # FIFO check on the grid: t + TT(e,t) nondecreasing in t.
        arrivals_grid = times[None, :] + tt
        bad = np.argwhere(np.diff(arrivals_grid, axis=1) < -1e-12)
        if bad.size:
            e_bad = int(bad[0][0]) + 1
            raise EvalError(
                f"tdshortest: یال {e_bad} خاصیت FIFO را نقض "
                "می‌کند؛ دیرتر حرکت‌کردن نباید زودتر رسیدن "
                "بدهد، پس TT را اصلاح کن")
        adjacency = [[] for _ in range(n)]
        for e in range(edges.shape[0]):
            u, v = int(edges[e, 0]) - 1, int(edges[e, 1]) - 1
            adjacency[u].append((v, e))

        def travel(e, t):
            return float(np.interp(t, times, tt[e]))

        dist = [np.inf] * n
        prev = [None] * n
        dist[source] = depart
        heap = [(depart, source)]
        settled = [False] * n
        while heap:
            t_here, u = heapq.heappop(heap)
            if settled[u]:
                continue
            settled[u] = True
            if u == target:
                break
            for v, e in adjacency[u]:
                arrive = t_here + travel(e, t_here)
                if arrive < dist[v] - 1e-12:
                    dist[v] = arrive
                    prev[v] = (u, e, t_here, arrive)
                    heapq.heappush(heap, (arrive, v))
        if not np.isfinite(dist[target]):
            raise EvalError(
                "tdshortest: از مبدأ به مقصد مسیر جهت‌داری نیست")
        path = [target]
        legs = []
        node = target
        while node != source:
            u, e, t_dep, t_arr = prev[node]
            legs.append([u + 1, node + 1, t_dep, t_arr,
                         t_arr - t_dep])
            path.append(u)
            node = u
        path = path[::-1]
        legs = legs[::-1]
        fields = ["travelTime", "depart", "legs", "nEdges"]
        row = {
            "travelTime": np.array([[dist[target] - depart]]),
            "depart": np.array([[depart]]),
            "legs": (np.array(legs, dtype=float) if legs
                     else np.zeros((0, 5))),
            "nEdges": np.array([[float(len(legs))]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](
            it, [np.array([[float(v + 1) for v in path]]),
                 np.array([[dist[target]]]), info])

    help_text = (
        "[path, arrival, info] = tdshortest(edges, times, TT, "
        "source, target, depart)\n"
        "کوتاه‌ترین مسیر وابسته به زمان (زودترین رسیدن): edges "
        "ماتریس m×2 یال‌های جهت‌دار [مبدأ مقصد]، times شبکهٔ "
        "زمانی صعودی و TT(e,t) زمان سفر یال e با حرکت در "
        "times(t) است؛ میان نقاط شبکه درون‌یابی خطی و بیرون آن "
        "ثابت است. خاصیت FIFO — دیرتر حرکت‌کردن هرگز زودتر "
        "رسیدن نمی‌دهد — روی شبکه وارسی می‌شود و نقض آن خطاست؛ "
        "با FIFO، دایکسترای برچسب‌گذار با زمان رسیدن به‌جای "
        "فاصله دقیق است و انتظار کشیدن هیچ‌گاه سود ندارد. path "
        "گره‌های مسیر، arrival زمان رسیدن و info زمان سفر کل و "
        "جدول قطعه‌ها [مبدأ مقصد حرکت رسیدن مدت] را می‌دهد.\n"
        "مثال: [path, arrival, info] = tdshortest("
        "[1 2; 2 4; 1 3; 3 4], [0 60], "
        "[10 30; 10 10; 25 25; 25 25], 1, 4, 0)")
    return {"tdshortest": (tdshortest, help_text, (6, 3),
                           "جعبه‌ابزار مهندسی صنایع")}
