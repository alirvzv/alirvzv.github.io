"""Phase 200: prioqueue -- discrete-event simulation of a priority
queue (class 1 highest), nonpreemptive or preemptive-resume (single
server), with per-class statistics and Cobham / Erlang-C theory
values for comparison."""
import heapq
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def prioqueue(it, a):
        if len(a) < 2:
            raise EvalError("prioqueue: prioqueue(lambda, mu, servers)")
        lam = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
        if lam.size == 0 or not np.isfinite(lam).all() or \
                (lam <= 0).any():
            raise EvalError("prioqueue: lambda نرخ ورود هر کلاس "
                            "(مثبت) است؛ کلاس 1 بالاترین اولویت")
        K = lam.size
        mu = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
        if mu.size == 1:
            mu = np.full(K, mu[0])
        if mu.size != K or not np.isfinite(mu).all() or (mu <= 0).any():
            raise EvalError(f"prioqueue: mu اسکالر یا بردار {K} "
                            "کلاسیِ مثبت است")
        servers = 1
        rest = list(a[2:])
        if rest and H["text_of"](rest[0]) is None:
            servers = int(H["scalar"](rest[0]))
            rest = rest[1:]
        if servers < 1:
            raise EvalError("prioqueue: شمار خدمت‌دهنده دست‌کم 1 است")
        opts = H["name_value"]("prioqueue", rest,
                               ["Arrivals", "Seed", "Preemptive",
                                "Warmup"])
        arrivals = int(H["scalar"](opts["Arrivals"])) \
            if "Arrivals" in opts else 20000
        if arrivals < 100 or arrivals > 2000000:
            raise EvalError("prioqueue: Arrivals میان 100 و 2000000 است")
        seed = int(H["scalar"](opts["Seed"])) if "Seed" in opts else 1
        preemptive = False
        if "Preemptive" in opts:
            v = opts["Preemptive"]
            t = H["text_of"](v)
            preemptive = (t.strip().lower() in ("true", "on", "yes")) \
                if t is not None else H["scalar"](v) != 0
        if preemptive and servers != 1:
            raise EvalError("prioqueue: قطع خدمت (Preemptive) فقط با "
                            "یک خدمت‌دهنده پشتیبانی می‌شود")
        warmup = H["scalar"](opts["Warmup"]) if "Warmup" in opts \
            else 0.1
        if not 0 <= warmup < 0.9:
            raise EvalError("prioqueue: Warmup کسری میان 0 و 0.9 است")
        rho_k = lam / (servers * mu)
        rho = rho_k.sum()
        if rho >= 1:
            raise EvalError(
                f"prioqueue: صف ناپایدار است؛ بهره‌برداری کل "
                f"{rho:.3f} >= 1 (lambda یا servers را بنگر)")

        rng = np.random.default_rng(seed)
        # customer record: [cls, arrival, service_total, remaining,
        #                   first_start, order]
        events = []          # (time, kind, seq, payload) kind 0=done 1=arr
        seq = 0
        next_arr = rng.exponential(1.0 / lam)
        for k in range(K):
            heapq.heappush(events, (next_arr[k], 1, seq, k))
            seq += 1
        waiting = []         # heap (cls, arrival, seq, customer)
        in_service = {}      # token -> [customer, finish, start]
        token = 0
        arrived = 0
        busy_time = 0.0
        last_t = 0.0
        stats = []           # (cls, wait, system, order)
        warm_cut = int(warmup * arrivals)

        def start_service(cust, t):
            nonlocal token, seq
            token += 1
            if cust[4] is None:
                cust[4] = t
            finish = t + cust[3]
            in_service[token] = [cust, finish, t]
            heapq.heappush(events, (finish, 0, seq, token))
            seq += 1

        while events:
            t, kind, _, payload = heapq.heappop(events)
            busy_time += len(in_service) * (t - last_t)
            last_t = t
            if kind == 1:                       # arrival
                k = payload
                if arrived < arrivals:
                    arrived += 1
                    cust = [k, t, rng.exponential(1.0 / mu[k]),
                            0.0, None, arrived]
                    cust[3] = cust[2]
                    # schedule next arrival of this class
                    if arrived < arrivals:
                        heapq.heappush(
                            events,
                            (t + rng.exponential(1.0 / lam[k]), 1,
                             seq, k))
                        seq += 1
                    if len(in_service) < servers:
                        start_service(cust, t)
                    elif preemptive and in_service:
                        (tok, (cur, finish, st)), = \
                            list(in_service.items())
                        if k < cur[0]:
                            # preempt: remaining service resumes later
                            cur[3] = finish - t
                            del in_service[tok]
                            heapq.heappush(waiting,
                                           (cur[0], cur[1], seq, cur))
                            seq += 1
                            start_service(cust, t)
                        else:
                            heapq.heappush(waiting, (k, t, seq, cust))
                            seq += 1
                    else:
                        heapq.heappush(waiting, (k, t, seq, cust))
                        seq += 1
            else:                               # completion
                tok = payload
                if tok not in in_service:
                    continue                    # preempted, stale event
                cust, finish, st = in_service.pop(tok)
                system = t - cust[1]
                stats.append((cust[0], system - cust[2], system,
                              cust[5]))
                while waiting and len(in_service) < servers:
                    _, _, _, nxt = heapq.heappop(waiting)
                    start_service(nxt, t)
            if arrived >= arrivals and not in_service and not waiting:
                break
        makespan = last_t
        tbl = np.zeros((K, 8))
        for k in range(K):
            rows = [(w, s) for (c, w, s, o) in stats
                    if c == k and o > warm_cut]
            served = sum(1 for (c, w, s, o) in stats if c == k)
            if rows:
                mw = float(np.mean([r[0] for r in rows]))
                ms = float(np.mean([r[1] for r in rows]))
            else:
                mw = ms = np.nan
            tbl[k] = [k + 1, lam[k], rho_k[k], mw, ms,
                      lam[k] * mw if rows else np.nan,
                      len(rows) / makespan if makespan else np.nan,
                      served]
        # ---- theory
        theory_wait = np.full(K, np.nan)
        if servers == 1:
            sigma = np.cumsum(lam / mu)
            W0 = float(np.sum(lam / mu ** 2))     # sum lam E[S^2]/2
            for k in range(K):
                s_prev = sigma[k - 1] if k else 0.0
                if preemptive:
                    W0k = float(np.sum(lam[:k + 1] / mu[:k + 1] ** 2))
                    resp = (1.0 / mu[k]) / (1 - s_prev) + \
                        W0k / ((1 - s_prev) * (1 - sigma[k]))
                    theory_wait[k] = resp - 1.0 / mu[k]
                else:
                    theory_wait[k] = W0 / ((1 - s_prev) *
                                           (1 - sigma[k]))
        elif K == 1:
            # Erlang C
            a_load = lam[0] / mu[0]
            terms = [a_load ** i / math.factorial(i)
                     for i in range(servers)]
            last = a_load ** servers / math.factorial(servers) * \
                servers / (servers - a_load)
            p_wait = last / (sum(terms) + last)
            theory_wait[0] = p_wait / (servers * mu[0] - lam[0])
        info = H["StructArray"](
            ["Utilization", "TheoryWait", "TheorySystem", "Makespan",
             "Arrivals", "Preemptive"],
            [[{"Utilization": np.array(
                   [[busy_time / (servers * makespan)
                     if makespan else np.nan]]),
               "TheoryWait": theory_wait.reshape(-1, 1),
               "TheorySystem": (theory_wait + 1.0 / mu).reshape(-1, 1),
               "Makespan": np.array([[makespan]]),
               "Arrivals": np.array([[float(arrivals)]]),
               "Preemptive": H["logical_scalar"](preemptive)}]])
        return H["multi_out"](it, [tbl, info])

    cat = "جعبه‌ابزار مهندسی صنایع"
    return {
        "prioqueue": (prioqueue,
            "[tbl, info] = prioqueue(lambda, mu, servers, 'Arrivals', N, 'Seed', s, 'Preemptive', tf)\n"
            "شبیه‌سازی رویدادگسستهٔ صف اولویت‌دار M/M/c: lambda نرخ ورود هر کلاس (کلاس 1 بالاترین اولویت، درون کلاس FIFO) و mu نرخ خدمت هر کلاس (اسکالر یا بردار). پیش‌فرض بی‌قطع خدمت است؛ 'Preemptive',true قطع و ادامهٔ خدمت با یک خدمت‌دهنده است. 'Arrivals' شمار ورودهای شبیه‌سازی (پیش‌فرض 20000)، 'Seed' بذر قطعی و 'Warmup' کسر آغازین حذف‌شده از آمار (پیش‌فرض 0.1) است. tbl سطر هر کلاس [class lambda rho meanWait meanSystem meanQueue throughput served] و info بهره‌برداری و TheoryWait و TheorySystem نظری (کابهام برای تک‌خدمت‌دهنده و ارلانگ C برای تک‌کلاس چندخدمت‌دهنده؛ وگرنه NaN) است. بهره‌برداری کل >= 1 خطاست.\n"
            "مثال: [tbl, info] = prioqueue([0.3 0.4], 1, 1, 'Arrivals', 5000)",
            (-1, 2), cat),
    }
