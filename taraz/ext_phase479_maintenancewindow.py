"""Phase 479: single machine with maintenance windows.

maintenancewindow(p, d, w, windows): minimise sum w_j T_j on one
machine that is unavailable during the given [start, end) windows.
Jobs are nonpreemptive and non-resumable: a job that would cross a
window starts after it instead.

Exact DP over subsets keeping, for each subset, the Pareto frontier
of (completion time, cost) pairs -- with windows the completion time
of a set depends on its order, so one number per subset no longer
suffices.  Exact up to 15 jobs (entry-capped); ATC dispatch with
window-aware simulation plus insertion local search beyond that.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(
                f"maintenancewindow: {what} باید عددی باشد") from None
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"maintenancewindow: {what} بردار عددی "
                            "ناتهی و متناهی است")
        return a.ravel()

    def maintenancewindow(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError("maintenancewindow سه یا چهار ورودی "
                            "می‌خواهد: [cost, info] = "
                            "maintenancewindow(p, d, w, windows)")
        p = vec(a[0], "p")
        d = vec(a[1], "d")
        w = vec(a[2], "w")
        n = len(p)
        if len(d) != n or len(w) != n:
            raise EvalError("maintenancewindow: p و d و w هم‌اندازه‌اند")
        if np.any(p <= 0) or np.any(d < 0) or np.any(w < 0):
            raise EvalError("maintenancewindow: زمان پردازش مثبت، "
                            "سررسید و وزن نامنفی است")
        if n > 500:
            raise EvalError("maintenancewindow: حداکثر 500 کار "
                            "پشتیبانی می‌شود")
        windows = []
        if len(a) == 4:
            try:
                W = np.asarray(H["as_array"](a[3]), dtype=float)
            except Exception:
                raise EvalError("maintenancewindow: windows باید "
                                "عددی باشد") from None
            if W.size:
                if W.ndim != 2 or W.shape[1] != 2 \
                        or not np.all(np.isfinite(W)):
                    raise EvalError("maintenancewindow: windows ماتریس "
                                    "W×2 از [آغاز پایان] است")
                if np.any(W[:, 0] < 0) or np.any(W[:, 1] <= W[:, 0]):
                    raise EvalError("maintenancewindow: هر پنجره آغاز "
                                    "نامنفی و پایان بزرگ‌تر از آغاز "
                                    "می‌خواهد")
                for s, e in sorted(W.tolist()):
                    if windows and s <= windows[-1][1]:
                        windows[-1][1] = max(windows[-1][1], e)
                    else:
                        windows.append([s, e])

        def start_finish(t, pj):
            """Earliest feasible (start, finish) at or after t."""
            start = t
            for s, e in windows:
                if start < e and start + pj > s:
                    start = e
            return start, start + pj

        def evaluate(seq):
            t = 0.0
            cost = 0.0
            starts, fins = [], []
            for j in seq:
                st, fin = start_finish(t, p[j])
                starts.append(st)
                fins.append(fin)
                cost += w[j] * max(0.0, fin - d[j])
                t = fin
            return cost, starts, fins

        # ATC heuristic + insertion local search (also the incumbent).
        p_avg = float(p.mean())
        best_seq, best_cost = None, float("inf")
        for kpar in (0.5, 1.0, 2.0, 4.0):
            remaining = set(range(n))
            t = 0.0
            seq = []
            while remaining:
                def index(j, t=t):
                    slack = max(d[j] - p[j] - t, 0.0)
                    return (w[j] / p[j]) * np.exp(
                        -slack / (kpar * p_avg))
                j = max(remaining, key=index)
                seq.append(j)
                remaining.discard(j)
                t = start_finish(t, p[j])[1]
            c, _, _ = evaluate(seq)
            if c < best_cost:
                best_cost, best_seq = c, list(seq)
        seq = list(best_seq)
        improved = True
        rounds = 0
        while improved and rounds < 20 and n <= 150:
            improved = False
            rounds += 1
            for i in range(n):
                for k in range(n):
                    if i == k:
                        continue
                    cand = list(seq)
                    job = cand.pop(i)
                    cand.insert(k, job)
                    c, _, _ = evaluate(cand)
                    if c < best_cost - 1e-9:
                        best_cost, seq = c, cand
                        improved = True
                        break
                if improved:
                    break
        best_seq = seq

        optimal = False
        if n <= 15:
            # Layer-by-layer Pareto DP.  Entry: (time, cost, parent
            # entry id, job).  Frontiers are pruned before expansion.
            entries = {0: (0.0, 0.0, -1, -1)}
            next_id = 1
            frontier = {0: [0]}
            masks_by_size = [[] for _ in range(n + 1)]
            for mask in range(1 << n):
                masks_by_size[bin(mask).count("1")].append(mask)
            aborted = False
            for s in range(n):
                if aborted:
                    break
                for mask in masks_by_size[s]:
                    ids = frontier.get(mask)
                    if not ids:
                        continue
                    for eid in ids:
                        t, c, _, _ = entries[eid]
                        for j in range(n):
                            if mask >> j & 1:
                                continue
                            _, fin = start_finish(t, p[j])
                            nc = c + w[j] * max(0.0, fin - d[j])
                            tgt = mask | (1 << j)
                            lst = frontier.setdefault(tgt, [])
                            if any(entries[x][0] <= fin + 1e-12
                                   and entries[x][1] <= nc + 1e-12
                                   for x in lst):
                                continue
                            lst[:] = [x for x in lst
                                      if not (fin <= entries[x][0]
                                              + 1e-12
                                              and nc <= entries[x][1]
                                              + 1e-12)]
                            entries[next_id] = (fin, nc, eid, j)
                            lst.append(next_id)
                            next_id += 1
                            if next_id > 2_000_000:
                                aborted = True
                                break
                        if aborted:
                            break
                    if aborted:
                        break
            if not aborted:
                full = (1 << n) - 1
                eid = min(frontier[full],
                          key=lambda x: entries[x][1])
                seq = []
                while eid != 0:
                    _, _, parent, j = entries[eid]
                    seq.append(j)
                    eid = parent
                seq.reverse()
                best_seq = seq
                best_cost = evaluate(seq)[0]
                optimal = True

        cost, starts, fins = evaluate(best_seq)
        idle = sum(starts[t] - (fins[t - 1] if t else 0.0)
                   for t in range(n))
        fields = ["cost", "sequence", "start", "completion",
                  "maintenanceIdle", "optimal"]
        row = {
            "cost": num(cost),
            "sequence": np.array([j + 1 for j in best_seq],
                                 dtype=float).reshape(1, -1),
            "start": np.array(starts).reshape(1, -1),
            "completion": np.array(fins).reshape(1, -1),
            "maintenanceIdle": num(idle),
            "optimal": H["logical_scalar"](bool(optimal)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cost), info])

    return {"maintenancewindow": (
        maintenancewindow,
        "[cost, info] = maintenancewindow(p, d, w, windows)\n"
        "تک‌ماشین با پنجره‌های نگهداری: کمینه‌سازی جریمهٔ دیرکرد "
        "وزن‌دار روی ماشینی که در بازه‌های windows (ماتریس W×2 از "
        "[آغاز پایان]) در دسترس نیست؛ کار قطع نمی‌شود و کاری که از "
        "پنجره بگذرد پس از آن آغاز می‌شود. تا ۱۵ کار برنامه‌ریزی "
        "پویای دقیق با جبههٔ پارتوی (زمان، هزینه) برای هر زیرمجموعه و "
        "پس از آن ATC با جست‌وجوی محلی. info توالی، آغاز و اتمام هر "
        "جایگاه، بیکاری ناشی از نگهداری و پرچم بهینگی را می‌دهد.\n"
        "مثال: [cost, info] = maintenancewindow([3 2 4], [6 5 12], "
        "[2 1 1], [4 7])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
