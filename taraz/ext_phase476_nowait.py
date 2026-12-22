"""Phase 476: no-wait flow shop (nowait).

nowait(P): P(j,m) processing of job j on machine m, permutation
schedule, and a job once started must run through all machines
without waiting (hot metal, chemical batches).  Between consecutive
jobs i then j the start of j must lag the start of i by at least
delay(i,j) = max_m (prefix_m(i) - prefix_{m-1}(j)), so the problem
is a shortest Hamiltonian path over the delay matrix plus the last
job's row sum.

Exact Held-Karp DP over subsets for n <= 16 (vectorised by subset
size); NEH insertion plus 2-opt / Or-opt local search beyond that.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def nowait(it, a):
        if len(a) != 1:
            raise EvalError("nowait یک ورودی می‌خواهد: "
                            "[cmax, info] = nowait(P)")
        try:
            P = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("nowait: P باید عددی باشد") from None
        if P.ndim != 2 or P.size == 0 or not np.all(np.isfinite(P)):
            raise EvalError("nowait: P ماتریس عددی ناتهی و متناهی است "
                            "(کار×ماشین)")
        if np.any(P < 0):
            raise EvalError("nowait: زمان پردازش نامنفی است")
        J, M = P.shape
        if J > 500:
            raise EvalError("nowait: حداکثر 500 کار پشتیبانی می‌شود")
        prefix = np.hstack([np.zeros((J, 1)), np.cumsum(P, axis=1)])
        # delay[i,j] = max_m prefix[i,m+1] - prefix[j,m]
        delay = np.max(prefix[:, 1:][:, None, :]
                       - prefix[:, :-1][None, :, :], axis=2)
        np.fill_diagonal(delay, 0.0)
        rowsum = P.sum(axis=1)
        lb = float(max(P.sum(axis=0).max(), rowsum.max()))
        if J > 1:
            incoming = delay + np.diag([np.inf] * J)
            min_in = incoming.min(axis=0)
            lb = max(lb, float(rowsum.min() + min_in.sum()
                               - min_in.max()))

        def cost_of(seq):
            c = float(rowsum[seq[-1]])
            for x, y in zip(seq, seq[1:]):
                c += delay[x, y]
            return c

        # NEH insertion on the delay cost.
        order = list(np.argsort(-rowsum, kind="stable"))
        seq = [order[0]]
        for job in order[1:]:
            best_pos, best_c = 0, float("inf")
            for pos in range(len(seq) + 1):
                cand = seq[:pos] + [job] + seq[pos:]
                c = cost_of(cand)
                if c < best_c:
                    best_c, best_pos = c, pos
            seq.insert(best_pos, job)
        best_seq, best_cost = list(seq), cost_of(seq)
        # 2-opt and Or-opt local search.
        improved = True
        rounds = 0
        while improved and rounds < 50:
            improved = False
            rounds += 1
            n = len(best_seq)
            for i in range(n):
                for k in range(i + 1, n):
                    cand = (best_seq[:i]
                            + best_seq[i:k + 1][::-1]
                            + best_seq[k + 1:])
                    c = cost_of(cand)
                    if c < best_cost - 1e-9:
                        best_seq, best_cost = cand, c
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue
            for seg in (1, 2, 3):
                for i in range(n - seg + 1):
                    rest = best_seq[:i] + best_seq[i + seg:]
                    piece = best_seq[i:i + seg]
                    for k in range(len(rest) + 1):
                        if k == i:
                            continue
                        cand = rest[:k] + piece + rest[k:]
                        c = cost_of(cand)
                        if c < best_cost - 1e-9:
                            best_seq, best_cost = cand, c
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break

        optimal = best_cost <= lb + 1e-9
        if J <= 16 and not optimal:
            size = 1 << J
            masks = np.arange(size)
            pop = np.zeros(size, dtype=np.int32)
            for j in range(J):
                pop += (masks >> j) & 1
            dp = np.full((size, J), np.inf)
            parent = np.full((size, J), -1, dtype=np.int32)
            for j in range(J):
                dp[1 << j, j] = 0.0
            for s in range(1, J):
                src = masks[pop == s]
                for j in range(J):
                    sel = ((src >> j) & 1) == 1
                    ssrc = src[sel]
                    base = dp[ssrc, j]
                    for k in range(J):
                        if k == j:
                            continue
                        selk = ((ssrc >> k) & 1) == 0
                        msrc = ssrc[selk]
                        cand = base[selk] + delay[j, k]
                        tgt = msrc | (1 << k)
                        better = cand < dp[tgt, k] - 1e-12
                        if np.any(better):
                            dp[tgt[better], k] = cand[better]
                            parent[tgt[better], k] = j
            full = size - 1
            last = int(np.argmin(dp[full] + rowsum))
            seq = []
            mask, j = full, last
            while j >= 0:
                seq.append(j)
                pj = int(parent[mask, j])
                mask &= ~(1 << j)
                j = pj
            seq.reverse()
            best_seq, best_cost = seq, cost_of(seq)
            optimal = True
            lb = best_cost

        starts_pos = np.zeros(J)
        for t in range(1, J):
            starts_pos[t] = starts_pos[t - 1] \
                + delay[best_seq[t - 1], best_seq[t]]
        start_m = np.zeros((J, M))
        for t, j in enumerate(best_seq):
            start_m[j] = starts_pos[t] + prefix[j, :-1]
        cmax = float(starts_pos[-1] + rowsum[best_seq[-1]])
        fields = ["cmax", "sequence", "startTimes", "start", "delay",
                  "lowerBound", "optimal"]
        row = {
            "cmax": num(cmax),
            "sequence": np.array([j + 1 for j in best_seq],
                                 dtype=float).reshape(1, -1),
            "startTimes": starts_pos.reshape(1, -1),
            "start": start_m,
            "delay": delay,
            "lowerBound": num(lb),
            "optimal": H["logical_scalar"](bool(optimal)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cmax), info])

    return {"nowait": (
        nowait,
        "[cmax, info] = nowait(P)\n"
        "فلو‌شاپ بدون انتظار: P(j,m) زمان کار j روی ماشین m است، "
        "توالی روی همهٔ ماشین‌ها یکی است و کار پس از آغاز بدون توقف "
        "از همهٔ ماشین‌ها می‌گذرد. فاصلهٔ آغاز دو کار پیاپی از ماتریس "
        "تأخیر می‌آید و مسئله مسیر همیلتونی کوتاه‌ترین است: تا ۱۶ کار "
        "برنامه‌ریزی پویای هلد–کارپ دقیق و پس از آن NEH با جست‌وجوی "
        "محلی. info توالی، زمان آغاز هر جایگاه، آغاز هر عملیات، "
        "ماتریس تأخیر، کران پایین و پرچم بهینگی را می‌دهد.\n"
        "مثال: [cmax, info] = nowait([3 2; 2 4; 4 1])",
        (1, 2), "جعبه‌ابزار مهندسی صنایع")}
