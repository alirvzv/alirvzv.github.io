"""Phase 504: cyclic polling system (polling).

One server cycles through N Poisson queues with exponential service
and deterministic switch-over times, under exhaustive, gated or
1-limited discipline.  Mean waiting has no elementary closed form
for asymmetric polling, so it is estimated by a seeded discrete-
event simulation with warm-up deletion and batch-means confidence
intervals, reported beside the exact cycle time S/(1-rho) and exact
utilisations so the simulation can be audited against theory.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"polling: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a) or a.ndim != 2 or min(a.shape) != 1 \
                or a.size == 0:
            raise EvalError(f"polling: {what} باید بردار ناتهی حقیقی باشد")
        a = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(a)):
            raise EvalError(f"polling: {what} نباید NaN یا Inf داشته باشد")
        return a

    def polling(it, a):
        if not 3 <= len(a) <= 6:
            raise EvalError(
                "polling سه تا شش ورودی می‌خواهد: [table, summary] = "
                "polling(lambda, mu, switch, discipline, seed, nArrivals)")
        lam = _vec(a[0], "lambda (نرخ ورود هر صف)")
        mu = _vec(a[1], "mu (نرخ خدمت هر صف)")
        if lam.size != mu.size:
            raise EvalError("polling: lambda و mu باید هم‌اندازه باشند")
        n_q = lam.size
        if n_q > 50:
            raise EvalError("polling: شمار صف‌ها حداکثر 50 است")
        if np.any(lam <= 0) or np.any(mu <= 0):
            raise EvalError("polling: lambda و mu باید مثبت باشند")
        switch = _vec(a[2], "switch (زمان تعویض پس از هر صف)")
        if switch.size == 1:
            switch = np.full(n_q, switch[0])
        if switch.size != n_q or np.any(switch < 0):
            raise EvalError(
                "polling: switch اسکالر یا بردار نامنفی هم‌اندازهٔ "
                "lambda است")
        discipline = "exhaustive"
        if len(a) >= 4:
            discipline = H["text_of"](a[3])
            if discipline is None or discipline.strip().lower() not in (
                    "exhaustive", "gated", "limited"):
                raise EvalError(
                    "polling: discipline باید 'exhaustive' یا 'gated' "
                    "یا 'limited' باشد")
            discipline = discipline.strip().lower()
        seed = 1
        if len(a) >= 5:
            s = _vec(a[4], "seed")
            if s.size != 1 or s[0] != round(s[0]) or s[0] < 0:
                raise EvalError("polling: seed عدد صحیح نامنفی است")
            seed = int(s[0])
        n_arr = 100000
        if len(a) >= 6:
            s = _vec(a[5], "nArrivals")
            if s.size != 1 or s[0] != round(s[0]) \
                    or not 1000 <= s[0] <= 2000000:
                raise EvalError(
                    "polling: nArrivals عدد صحیح میان 1000 و 2000000 است")
            n_arr = int(s[0])
        rho_i = lam / mu
        rho = float(rho_i.sum())
        if rho >= 1.0:
            raise EvalError(
                "polling: سامانه ناپایدار است؛ مجموع lambda(i)/mu(i) "
                "باید از 1 کمتر باشد")
        rng = np.random.default_rng(seed)
        total_lam = float(lam.sum())
        inter = rng.exponential(1.0 / total_lam, n_arr)
        arr_time = np.cumsum(inter)
        cdf = np.cumsum(lam) / total_lam
        queue_id = np.searchsorted(cdf, rng.random(n_arr))
        arrivals = []
        services = []
        global_idx = []
        for i in range(n_q):
            mask = queue_id == i
            arrivals.append(arr_time[mask])
            global_idx.append(np.flatnonzero(mask))
            services.append(rng.exponential(1.0 / mu[i], int(mask.sum())))
        warm = n_arr // 10
        waits = [[] for _ in range(n_q)]
        ptr = [0] * n_q          # next unserved customer per queue
        counts = [len(arrivals[i]) for i in range(n_q)]
        served = 0
        t = 0.0
        cur = 0
        cycle_starts = []
        while served < n_arr:
            if cur == 0:
                cycle_starts.append(t)
            arr_i = arrivals[cur]
            # Customers present at the polling instant.  Only the
            # gated discipline needs the full count; capping the scan
            # at one keeps exhaustive/limited visits O(1) instead of
            # rescanning the whole backlog at every visit.
            present = 0
            cap = math.inf if discipline == "gated" else 1
            while present < cap and ptr[cur] + present < counts[cur] \
                    and arr_i[ptr[cur] + present] <= t:
                present += 1
            if present == 0:
                # Idle jump: if every queue is empty, advance to the
                # next arrival instead of spinning through switches.
                nxt_t, nxt_q = math.inf, -1
                any_present = False
                for i in range(n_q):
                    if ptr[i] < counts[i]:
                        if arrivals[i][ptr[i]] <= t:
                            any_present = True
                            break
                        if arrivals[i][ptr[i]] < nxt_t:
                            nxt_t, nxt_q = arrivals[i][ptr[i]], i
                if not any_present and nxt_q >= 0 \
                        and switch.sum() == 0:
                    # Only with zero switch-over may the server jump
                    # to the next arrival; otherwise it must finish
                    # its switch cycle (the vacation) first.
                    t = float(nxt_t)
                    cur = nxt_q
                    continue
                t += switch[cur]
                cur = (cur + 1) % n_q
                continue
            if discipline == "gated":
                todo = present
            elif discipline == "limited":
                todo = 1
            else:
                todo = math.inf
            done_here = 0
            while done_here < todo and ptr[cur] < counts[cur] \
                    and arr_i[ptr[cur]] <= t:
                k = ptr[cur]
                if global_idx[cur][k] >= warm:
                    waits[cur].append(t - arr_i[k])
                t += services[cur][k]
                ptr[cur] += 1
                served += 1
                done_here += 1
            if served >= n_arr:
                break
            t += switch[cur]
            cur = (cur + 1) % n_q
        table = np.zeros((n_q, 8))
        for i in range(n_q):
            w = np.asarray(waits[i], dtype=float)
            if w.size == 0:
                raise EvalError(
                    "polling: برای یک صف نمونهٔ کافی نیامد؛ nArrivals "
                    "را بیشتر کنید")
            mean_w = float(w.mean())
            batches = np.array_split(w, 20)
            batch_means = np.array([b.mean() for b in batches if b.size])
            half = 1.96 * float(batch_means.std(ddof=1)) \
                / math.sqrt(len(batch_means)) if len(batch_means) > 1 else 0.0
            table[i] = [lam[i], rho_i[i], mean_w, half,
                        mean_w + 1.0 / mu[i], lam[i] * mean_w,
                        float(np.percentile(w, 95)), float(w.size)]
        cycle_exact = float(switch.sum() / (1.0 - rho))
        starts = np.asarray(cycle_starts)
        # Drop the first tenth of cycles as warm-up for the sim cycle.
        starts = starts[len(starts) // 10:]
        cycle_sim = float(np.diff(starts).mean()) if starts.size > 2 \
            else cycle_exact
        weighted_wq = float(np.sum(lam * table[:, 2]) / total_lam)
        fields = ["cycleTime", "cycleSim", "utilization", "weightedWq",
                  "throughput", "numQueues", "discipline"]
        summary = H["StructArray"](fields, [[{
            "cycleTime": np.array([[cycle_exact]]),
            "cycleSim": np.array([[cycle_sim]]),
            "utilization": np.array([[rho]]),
            "weightedWq": np.array([[weighted_wq]]),
            "throughput": np.array([[total_lam]]),
            "numQueues": np.array([[float(n_q)]]),
            "discipline": discipline,
        }]])
        return H["multi_out"](it, [table, summary])

    help_text = (
        "[table, summary] = polling(lambda, mu, switch, discipline, "
        "seed, nArrivals)\n"
        "سامانهٔ نظرسنجی چرخه‌ای: یک خدمت‌دهنده میان صف‌های پواسونی "
        "با نرخ ورود lambda و نرخ خدمت نمایی mu می‌چرخد و پس از هر صف "
        "زمان تعویض switch را می‌پردازد. discipline برابر 'exhaustive' "
        "(تخلیهٔ کامل)، 'gated' (فقط حاضران لحظهٔ سرکشی) یا 'limited' "
        "(یک مشتری در هر سرکشی) است. انتظار میانگین فرم بستهٔ ساده "
        "ندارد، پس با شبیه‌سازی رویداد گسستهٔ بذردار، حذف گرم‌شدن و "
        "فاصلهٔ اطمینان دسته‌ای برآورد می‌شود؛ ستون‌های table: lambda، "
        "بهره‌برداری صف، Wq و نیم‌پهنای فاصلهٔ اطمینانش، W، Lq، صدک "
        "95 انتظار و شمار نمونه. summary زمان چرخهٔ دقیق "
        "sum(switch)/(1-rho) را کنار چرخهٔ شبیه‌سازی می‌گذارد تا "
        "برآورد سنجیدنی باشد. شرط پایداری sum(lambda./mu)<1.\n"
        "مثال: [t, s] = polling([1 1], [4 4], 0.5, 'gated')")
    return {"polling": (polling, help_text, (-1, 2),
                        "جعبه‌ابزار مهندسی صنایع")}
