"""Phase 449: call centre with abandonment (Erlang-A).

Seeded discrete-event simulation of M/M/c+M: Poisson arrivals at
rate lambda, exponential service at rate mu per agent, exponential
patience with rate theta (theta = 0 means callers never abandon).
Alongside the simulation, the exact stationary Erlang-A measures are
computed from the birth-death balance equations, so the simulated
abandonment can be checked against theory in the same call.
"""
import heapq
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def sc(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"callcenter: {what} باید عددی باشد") \
                from None
        if a.size != 1 or not np.isfinite(a.ravel()[0]):
            raise EvalError(f"callcenter: {what} اسکالر متناهی است")
        return float(a.ravel()[0])

    def erlang_a(lam, mu, c, theta):
        """Exact stationary measures, or NaNs when unstable."""
        if theta == 0 and lam >= c * mu:
            return (np.nan,) * 4
        w = [1.0]
        total = 1.0
        n = 0
        while n < 200000:
            n += 1
            death = min(n, c) * mu + max(0, n - c) * theta
            w.append(w[-1] * lam / death)
            total += w[-1]
            if n > c and w[-1] < 1e-16 * total and lam < death:
                break
        w = np.array(w) / total
        states = np.arange(len(w))
        queue = np.maximum(0, states - c)
        abandon = theta * float(np.sum(queue * w)) / lam
        wait_prob = float(np.sum(w[c:]))
        occupancy = float(np.sum(np.minimum(states, c) * w)) / c
        avg_queue = float(np.sum(queue * w))
        return abandon, wait_prob, occupancy, avg_queue

    def callcenter(it, a):
        if not 3 <= len(a) <= 7:
            raise EvalError("callcenter سه تا هفت ورودی می‌خواهد: "
                            "[info] = callcenter(lambda, mu, agents, "
                            "theta, nCalls, seed, threshold)")
        lam = sc(a[0], "lambda")
        mu = sc(a[1], "mu")
        agents = sc(a[2], "agents")
        theta = sc(a[3], "theta") if len(a) >= 4 else 0.0
        n = sc(a[4], "nCalls") if len(a) >= 5 else 10000.0
        seed = sc(a[5], "seed") if len(a) >= 6 else 1.0
        threshold = sc(a[6], "threshold") if len(a) >= 7 else 0.0
        if lam <= 0 or mu <= 0:
            raise EvalError("callcenter: lambda و mu مثبت‌اند")
        if agents < 1 or agents != int(agents):
            raise EvalError("callcenter: agents عدد صحیح مثبت است")
        agents = int(agents)
        if theta < 0:
            raise EvalError("callcenter: theta (نرخ رهاکردن) منفی "
                            "نمی‌شود؛ صفر یعنی بدون رهاکردن")
        if n < 1 or n != int(n) or n > 500000:
            raise EvalError("callcenter: nCalls عدد صحیح میان 1 و "
                            "500000 است")
        n = int(n)
        if seed < 0 or seed != int(seed):
            raise EvalError("callcenter: seed عدد صحیح نامنفی است")
        if threshold < 0:
            raise EvalError("callcenter: threshold منفی نمی‌شود")
        rng = np.random.default_rng(int(seed))

        arrivals = np.cumsum(rng.exponential(1.0 / lam, n))
        service = rng.exponential(1.0 / mu, n)
        patience = rng.exponential(1.0 / theta, n) if theta > 0 \
            else np.full(n, np.inf)
        # state: 0 not arrived, 1 waiting, 2 in service, 3 done, 4 left
        state = np.zeros(n, dtype=int)
        wait = np.full(n, np.nan)
        heap = []              # (time, kind, seq, call) 0=end 1=arr 2=left
        seq = 0
        for j in range(n):
            heapq.heappush(heap, (float(arrivals[j]), 1, seq, j))
            seq += 1
            if np.isfinite(patience[j]):
                heapq.heappush(heap,
                               (float(arrivals[j] + patience[j]), 2,
                                seq, j))
                seq += 1
        queue = deque()
        busy = 0
        q_len = 0
        max_q = 0
        last_t = 0.0
        q_area = 0.0
        busy_area = 0.0
        answered = 0
        abandoned = 0
        within = 0
        end_t = 0.0
        while heap:
            t, kind, _, j = heapq.heappop(heap)
            q_area += q_len * (t - last_t)
            busy_area += busy * (t - last_t)
            last_t = t
            end_t = t
            if kind == 1:
                state[j] = 1
                queue.append(j)
                q_len += 1
                max_q = max(max_q, q_len)
            elif kind == 2:
                if state[j] == 1:
                    state[j] = 4
                    q_len -= 1
                    abandoned += 1
                    wait[j] = patience[j]
                continue
            else:
                state[j] = 3
                busy -= 1
            while busy < agents and queue:
                k = queue.popleft()
                if state[k] != 1:
                    continue
                state[k] = 2
                q_len -= 1
                busy += 1
                answered += 1
                wait[k] = t - arrivals[k]
                if wait[k] <= threshold:
                    within += 1
                heapq.heappush(heap, (t + float(service[k]), 0, seq, k))
                seq += 1
        ans_wait = wait[state == 3]
        a_abandon, a_wait, a_occ, a_queue = erlang_a(lam, mu, agents,
                                                     theta)
        fields = ["answered", "abandoned", "abandonRate",
                  "serviceLevel", "asa", "meanWaitAll", "occupancy",
                  "avgQueue", "maxQueue", "simTime",
                  "analyticAbandon", "analyticWaitProb",
                  "analyticOccupancy", "analyticAvgQueue"]
        row = {
            "answered": num(answered),
            "abandoned": num(abandoned),
            "abandonRate": num(abandoned / n),
            "serviceLevel": num(within / n),
            "asa": num(np.mean(ans_wait)) if len(ans_wait)
            else num(np.nan),
            "meanWaitAll": num(np.nanmean(wait)),
            "occupancy": num(busy_area / (agents * end_t)),
            "avgQueue": num(q_area / end_t),
            "maxQueue": num(max_q),
            "simTime": num(end_t),
            "analyticAbandon": num(a_abandon),
            "analyticWaitProb": num(a_wait),
            "analyticOccupancy": num(a_occ),
            "analyticAvgQueue": num(a_queue),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [info])

    return {"callcenter": (
        callcenter,
        "[info] = callcenter(lambda, mu, agents, theta, nCalls, seed, "
        "threshold)\n"
        "مرکز تماس با رهاکردن (Erlang-A): ورود پواسون با نرخ lambda، "
        "خدمت نمایی با نرخ mu برای هر عامل و صبر نمایی با نرخ theta "
        "(صفر یعنی تماس‌گیرنده هرگز رها نمی‌کند). info شمار پاسخ‌داده و "
        "رهاکرده، نرخ رهاکردن، سطح خدمت (سهم همهٔ تماس‌ها که در "
        "threshold پاسخ گرفته‌اند)، میانگین انتظار پاسخ‌گرفته‌ها (ASA)، "
        "اشغال عامل‌ها و صف میانگین را از شبیه‌سازی بذر‌دار می‌دهد و "
        "همان سنجه‌ها را دقیق و تحلیلی از معادلات تولد-مرگ Erlang-A "
        "نیز کنارش می‌گذارد تا شبیه‌سازی با نظریه سنجیده شود.\n"
        "مثال: info = callcenter(2, 1, 3, 0.5, 20000, 7, 0.1)",
        (-1, 1), "جعبه‌ابزار مهندسی صنایع")}
