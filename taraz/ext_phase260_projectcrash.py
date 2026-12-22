"""Phase 260: project crashing with cost slopes, by LP (projectcrash)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        if H["text_of"](v) is not None:
            raise EvalError(
                f"projectcrash: {what} باید بردار عددی باشد، نه رشته")
        a = H["as_array"](v)
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                raise EvalError(f"projectcrash: {what} نباید مختلط باشد")
            a = a.real
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or min(a.shape) > 1:
            raise EvalError(
                f"projectcrash: {what} باید بردار سطری یا ستونی باشد")
        return a.reshape(-1)

    def projectcrash(it, a):
        if len(a) not in (4, 5):
            raise EvalError(
                "projectcrash چهار یا پنج ورودی می‌خواهد: "
                "[tbl, totalCost, makespan, info] = "
                "projectcrash(dur, pred, minDur, slope, target)")
        dur = _vec(a[0], "مدت‌های عادی (dur)")
        min_dur = _vec(a[2], "مدت‌های کمینه (minDur)")
        slope = _vec(a[3], "شیب‌های هزینه (slope)")
        n = dur.size
        if n == 0:
            raise EvalError("projectcrash: دست‌کم یک فعالیت لازم است")
        if min_dur.size != n or slope.size != n:
            raise EvalError(
                "projectcrash: dur و minDur و slope باید هم‌اندازه باشند "
                f"(هر سه {n} درایه)")
        for name, vec in (("dur", dur), ("minDur", min_dur),
                          ("slope", slope)):
            if not np.all(np.isfinite(vec)):
                raise EvalError(
                    f"projectcrash: {name} باید متناهی باشد (نه Inf و نه NaN)")
        if np.any(dur < 0) or np.any(min_dur < 0):
            raise EvalError("projectcrash: مدت فعالیت منفی نمی‌شود")
        if np.any(min_dur > dur + 1e-12):
            bad = int(np.nonzero(min_dur > dur + 1e-12)[0][0]) + 1
            raise EvalError(
                f"projectcrash: مدت کمینهٔ فعالیت {bad} از مدت عادی‌اش "
                "بیشتر است")
        if np.any(slope < 0):
            raise EvalError(
                "projectcrash: شیب هزینه منفی نمی‌شود؛ فشرده‌سازی "
                "هزینه دارد یا رایگان است")
        # Precedence: pred(i,j)=1 means i finishes before j starts; [] none.
        if H["text_of"](a[1]) is not None:
            raise EvalError(
                "projectcrash: pred باید ماتریس تقدم عددی یا [] باشد")
        pred_a = np.asarray(H["as_array"](a[1]), dtype=float)
        arcs = []
        if pred_a.size:
            if pred_a.shape != (n, n):
                raise EvalError(
                    f"projectcrash: pred باید ماتریس {n} در {n} باشد "
                    "یا [] برای نبودن تقدم")
            if np.any((pred_a != 0) & (pred_a != 1)):
                raise EvalError("projectcrash: درایه‌های pred فقط 0 یا 1 می‌شوند")
            if np.any(np.diag(pred_a) != 0):
                raise EvalError(
                    "projectcrash: فعالیت پیش‌نیاز خودش نمی‌شود (قطر pred)")
            arcs = [(i, j) for i in range(n) for j in range(n)
                    if pred_a[i, j] == 1]
        # Topological order (Kahn); a leftover node means a cycle.
        succ = [[] for _ in range(n)]
        indeg = [0] * n
        for i, j in arcs:
            succ[i].append(j)
            indeg[j] += 1
        topo = []
        ready = [i for i in range(n) if indeg[i] == 0]
        while ready:
            u = ready.pop(0)
            topo.append(u)
            for j in succ[u]:
                indeg[j] -= 1
                if indeg[j] == 0:
                    ready.append(j)
        if len(topo) != n:
            raise EvalError(
                "projectcrash: در تقدم‌ها چرخه هست و پروژه زمان‌بندی نمی‌شود")

        def longest(durations):
            finish = np.zeros(n)
            for u in topo:
                start = max([finish[i] for i, j in arcs if j == u],
                            default=0.0)
                finish[u] = start + durations[u]
            return float(finish.max()) if n else 0.0

        normal_ms = longest(dur)
        min_ms = longest(min_dur)
        target = min_ms
        if len(a) == 5:
            t_vec = _vec(a[4], "زمان هدف (target)")
            if t_vec.size != 1 or not np.isfinite(t_vec[0]):
                raise EvalError(
                    "projectcrash: target باید یک عدد اسکالر متناهی باشد")
            target = float(t_vec[0])
            if target < min_ms - 1e-9:
                raise EvalError(
                    f"projectcrash: هدف {target:g} دست‌یافتنی نیست؛ حتی با "
                    f"فشرده‌سازی کامل پروژه {min_ms:g} طول می‌کشد")
        goal = min(target, normal_ms)
        # LP: variables [start(0..n-1), reduction(0..n-1)]; minimize
        # slope'reduction s.t. start_j >= start_i + dur_i - red_i on arcs
        # and start_i + dur_i - red_i <= goal for every activity.
        from scipy.optimize import linprog
        c = np.concatenate([np.zeros(n), slope])
        rows, rhs = [], []
        for i, j in arcs:
            row = np.zeros(2 * n)
            row[i] = 1.0
            row[j] = -1.0
            row[n + i] = -1.0
            rows.append(row)
            rhs.append(-dur[i])
        for i in range(n):
            row = np.zeros(2 * n)
            row[i] = 1.0
            row[n + i] = -1.0
            rows.append(row)
            rhs.append(goal - dur[i])
        bounds = [(0, None)] * n + \
            [(0, float(dur[i] - min_dur[i])) for i in range(n)]
        res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs),
                      bounds=bounds, method="highs")
        if not res.success:
            raise EvalError(
                "projectcrash: حل برنامهٔ خطی فشرده‌سازی ناکام ماند: "
                + str(res.message))
        reduction = np.clip(res.x[n:], 0, dur - min_dur)
        reduction[reduction < 1e-9] = 0.0
        crashed = dur - reduction
        # Earliest-start schedule with the crashed durations.
        start = np.zeros(n)
        for u in topo:
            start[u] = max([start[i] + crashed[i] for i, j in arcs
                            if j == u], default=0.0)
        finish = start + crashed
        makespan = float(finish.max())
        cost_i = slope * reduction
        total = float(cost_i.sum())
        # Critical activities: zero slack against the crashed makespan.
        latest_finish = np.full(n, makespan)
        for u in reversed(topo):
            for j in succ[u]:
                latest_finish[u] = min(latest_finish[u],
                                       latest_finish[j] - crashed[j])
        slack = latest_finish - finish
        critical = np.nonzero(np.abs(slack) <= 1e-7)[0] + 1
        tbl = np.column_stack([
            np.arange(1, n + 1, dtype=float), start, finish, crashed,
            reduction, cost_i])
        info = H["StructArray"](
            ["normalMakespan", "minMakespan", "target", "critical"],
            [[{"normalMakespan": np.array([[normal_ms]]),
               "minMakespan": np.array([[min_ms]]),
               "target": np.array([[target]]),
               "critical": critical.reshape(1, -1).astype(float)
               if critical.size else np.empty((1, 0))}]])
        return H["multi_out"](it, [
            tbl, np.array([[total]]), np.array([[makespan]]), info])

    help_text = (
        "[tbl, totalCost, makespan, info] = projectcrash(dur, pred, minDur, slope, target)\n"
        "فشرده‌سازی پروژه با شیب هزینه، دقیق با برنامهٔ خطی: dur(i) مدت "
        "عادی فعالیت i، minDur(i) کمینهٔ مدت پس از فشرده‌سازی کامل و "
        "slope(i) هزینهٔ هر واحد کاهش مدت است؛ pred(i,j)=1 یعنی i پیش از j "
        "تمام شود ([] یعنی بی‌تقدم و چرخه خطاست). target زمان هدف پروژه "
        "است و ارزان‌ترین ترکیب فشرده‌سازی برای رسیدن به آن یافته می‌شود؛ "
        "بی‌target پروژه تا کمینهٔ ممکن فشرده می‌شود و هدف کمتر از آن "
        "کمینه خطاست و هدف بیشتر از مدت عادی هزینهٔ صفر دارد. tbl سطرهای "
        "[activity start finish duration reduction cost] با شروع زودترین، "
        "totalCost هزینهٔ کل فشرده‌سازی و makespan مدت نهایی است. info "
        "ساختار normalMakespan/minMakespan/target/critical است که critical "
        "فعالیت‌های بحرانی (شناوری صفر) در برنامهٔ فشرده است. خروجی تکی "
        "همان tbl است.\n"
        "مثال: [tbl, totalCost, makespan] = projectcrash([4 3 2], [0 0 1; 0 0 1; 0 0 0], [2 2 1], [10 5 100], 5)")
    return {"projectcrash": (projectcrash, help_text, (-1, 4),
                             "جعبه‌ابزار مهندسی صنایع")}
