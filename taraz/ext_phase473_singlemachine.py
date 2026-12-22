"""Phase 473: single machine weighted tardiness (singlemachine).

singlemachine(p, d, w) minimises sum_j w_j * max(0, C_j - d_j) on one
machine, no release dates, no preemption (1||sum w_j T_j, NP-hard).

Exact dynamic program over subsets for n <= 20 (the completion time
of a set is order-independent, so DP[S] = cheapest cost of scheduling
exactly the set S first); the transitions are vectorised by subset
size with numpy.  Beyond 20 jobs: ATC dispatch over a grid of the
look-ahead parameter plus insertion local search, with a valid (weak)
lower bound and optimal=false.  EDD and WSPT costs are reported for
comparison.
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
            raise EvalError(f"singlemachine: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"singlemachine: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel()

    def singlemachine(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError("singlemachine دو یا سه ورودی می‌خواهد: "
                            "[cost, info] = singlemachine(p, d, w)")
        p = vec(a[0], "p")
        d = vec(a[1], "d")
        w = vec(a[2], "w") if len(a) == 3 else np.ones_like(p)
        n = len(p)
        if len(d) != n or len(w) != n:
            raise EvalError("singlemachine: p و d و w هم‌اندازه‌اند")
        if np.any(p <= 0) or np.any(d < 0) or np.any(w < 0):
            raise EvalError("singlemachine: زمان پردازش مثبت، سررسید و "
                            "وزن نامنفی است")
        if n > 2000:
            raise EvalError("singlemachine: حداکثر 2000 کار پشتیبانی "
                            "می‌شود")

        def cost_of(seq):
            t = 0.0
            c = 0.0
            for j in seq:
                t += p[j]
                if t > d[j]:
                    c += w[j] * (t - d[j])
            return c

        edd = list(np.argsort(d, kind="stable"))
        wspt = list(np.argsort(-w / p, kind="stable"))
        edd_cost, wspt_cost = cost_of(edd), cost_of(wspt)
        # Valid lower bound: C_j >= p_j for every job, and the last
        # job completes at sum(p) so some job pays at least the
        # cheapest possible last-job tardiness.
        lb = float(np.sum(w * np.maximum(0.0, p - d)))
        lb = max(lb, float(np.min(w * np.maximum(0.0, p.sum() - d))))

        optimal = False
        if n <= 20:
            size = 1 << n
            masks = np.arange(size)
            csum = np.zeros(size)
            pop = np.zeros(size, dtype=np.int32)
            for j in range(n):
                bit = (masks >> j) & 1
                csum += bit * p[j]
                pop += bit
            dp = np.full(size, np.inf)
            dp[0] = 0.0
            choice = np.full(size, -1, dtype=np.int32)
            for s in range(n):
                src = masks[pop == s]
                base = dp[src]
                t0 = csum[src]
                for j in range(n):
                    sel = ((src >> j) & 1) == 0
                    ssrc = src[sel]
                    cand = base[sel] + w[j] * np.maximum(
                        0.0, t0[sel] + p[j] - d[j])
                    tgt = ssrc | (1 << j)
                    better = cand < dp[tgt] - 1e-12
                    if np.any(better):
                        dp[tgt[better]] = cand[better]
                        choice[tgt[better]] = j
            seq = []
            mask = size - 1
            while mask:
                j = int(choice[mask])
                seq.append(j)
                mask &= ~(1 << j)
            seq.reverse()
            optimal = True
            lb = float(dp[size - 1])
        else:
            p_avg = float(p.mean())
            best_seq, best_cost = None, float("inf")
            for kpar in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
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
                    t += p[j]
                c = cost_of(seq)
                if c < best_cost:
                    best_cost, best_seq = c, list(seq)
            for cand_seq in (edd, wspt):
                c = cost_of(cand_seq)
                if c < best_cost:
                    best_cost, best_seq = c, list(cand_seq)
            # Insertion local search (bounded work for large n).
            seq = best_seq
            improved = True
            rounds = 0
            while improved and rounds < 20:
                improved = False
                rounds += 1
                for i in range(n):
                    for k in range(n):
                        if i == k:
                            continue
                        cand = list(seq)
                        job = cand.pop(i)
                        cand.insert(k, job)
                        c = cost_of(cand)
                        if c < best_cost - 1e-9:
                            best_cost, seq = c, cand
                            improved = True
                            break
                    if improved:
                        break
                    if n > 150:
                        break
            seq = seq if n <= 150 else best_seq

        cost = cost_of(seq)
        completion = np.cumsum(p[seq])
        tardiness = np.maximum(0.0, completion - d[seq])
        fields = ["cost", "sequence", "completion", "tardiness",
                  "eddCost", "wsptCost", "lowerBound", "optimal"]
        row = {
            "cost": num(cost),
            "sequence": np.array([j + 1 for j in seq], dtype=float)
            .reshape(1, -1),
            "completion": completion.reshape(1, -1),
            "tardiness": tardiness.reshape(1, -1),
            "eddCost": num(edd_cost),
            "wsptCost": num(wspt_cost),
            "lowerBound": num(lb),
            "optimal": H["logical_scalar"](bool(optimal)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cost), info])

    return {"singlemachine": (
        singlemachine,
        "[cost, info] = singlemachine(p, d, w)\n"
        "تک‌ماشین با جریمهٔ دیرکرد وزن‌دار: کمینه‌سازی مجموع "
        "w_j*max(0, C_j-d_j) بدون زمان رهاسازی و بدون قطع کار. تا ۲۰ "
        "کار با برنامه‌ریزی پویای زیرمجموعه‌ای دقیق حل می‌شود و پس از "
        "آن با قاعدهٔ ATC و جست‌وجوی محلی درج. info توالی بهینه، زمان "
        "اتمام و دیرکرد هر جایگاه، هزینهٔ قواعد EDD و WSPT برای "
        "مقایسه، کران پایین و پرچم بهینگی را می‌دهد. وزن پیش‌فرض یک "
        "است.\n"
        "مثال: [cost, info] = singlemachine([3 2 4 1], [5 4 9 3], "
        "[2 1 3 1])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
