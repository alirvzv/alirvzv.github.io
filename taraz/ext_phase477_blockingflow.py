"""Phase 477: blocking flow shop (blockingflow).

blockingflow(P): permutation flow shop with zero buffer between
machines (RSb blocking).  A job that finishes on machine m but finds
machine m+1 occupied stays on m, blocking it.  Departure times obey
D(t,m) = max(D(t,m-1) + P(job_t,m), D(t-1,m+1)).

Exact branch and bound over permutations for n <= 11, with the
departure profile of the last placed job as state and machine-load
plus tail lower bounds; NEH insertion plus insertion local search
beyond that.  Reports total blocked time (finished but unable to
move) as well as the schedule.
"""
import random


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def blockingflow(it, a):
        if len(a) != 1:
            raise EvalError("blockingflow یک ورودی می‌خواهد: "
                            "[cmax, info] = blockingflow(P)")
        try:
            P = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("blockingflow: P باید عددی باشد") from None
        if P.ndim != 2 or P.size == 0 or not np.all(np.isfinite(P)):
            raise EvalError("blockingflow: P ماتریس عددی ناتهی و "
                            "متناهی است (کار×ماشین)")
        if np.any(P < 0):
            raise EvalError("blockingflow: زمان پردازش نامنفی است")
        J, M = P.shape
        if J > 500:
            raise EvalError("blockingflow: حداکثر 500 کار پشتیبانی "
                            "می‌شود")
        lb = float(P.sum(axis=1).max())
        # Machine bound: load of m plus cheapest head before m and
        # cheapest tail after m, over distinct jobs is not required
        # for validity of the relaxed bound.
        for m in range(M):
            head = min(float(P[j, :m].sum()) for j in range(J))
            tl = min(float(P[j, m + 1:].sum()) for j in range(J))
            lb = max(lb, head + float(P[:, m].sum()) + tl)

        Pl = P.tolist()

        def profile(seq):
            """Departure rows by position (plain lists)."""
            D = []
            for t, j in enumerate(seq):
                prev = D[t - 1] if t > 0 else None
                row = [0.0] * M
                for m in range(M):
                    ready = row[m - 1] if m > 0 else \
                        (prev[0] if prev else 0.0)
                    fin = ready + Pl[j][m]
                    if m + 1 < M and prev:
                        fin = max(fin, prev[m + 1])
                    row[m] = fin
                D.append(row)
            return D

        def cost_of(seq):
            prev = None
            for t, j in enumerate(seq):
                row = [0.0] * M
                for m in range(M):
                    ready = row[m - 1] if m > 0 else \
                        (prev[0] if prev else 0.0)
                    fin = ready + Pl[j][m]
                    if m + 1 < M and prev:
                        fin = max(fin, prev[m + 1])
                    row[m] = fin
                prev = row
            return prev[-1]

        # NEH insertion.
        order = list(np.argsort(-P.sum(axis=1), kind="stable"))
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
        rng = random.Random(477)
        for _ in range(20 if J > 11 else 0):
            cand = list(range(J))
            rng.shuffle(cand)
            # Insertion local search from the shuffled start.
            c = cost_of(cand)
            improved = True
            rounds = 0
            while improved and rounds < 30:
                improved = False
                rounds += 1
                for i in range(J):
                    for k in range(J):
                        if i == k:
                            continue
                        cc = list(cand)
                        job = cc.pop(i)
                        cc.insert(k, job)
                        v = cost_of(cc)
                        if v < c - 1e-9:
                            cand, c = cc, v
                            improved = True
                            break
                    if improved:
                        break
            if c < best_cost:
                best_seq, best_cost = list(cand), c
            if J > 60:
                break

        optimal = best_cost <= lb + 1e-9
        nodes = 0
        if J <= 11 and not optimal:
            # B&B: state = (placed tuple, departure profile of last).
            stack = [((), [0.0] * M)]
            capped = False
            while stack:
                placed, last_d = stack.pop()
                nodes += 1
                if nodes > 600000:
                    capped = True
                    break
                remaining = [j for j in range(J) if j not in placed]
                if not remaining:
                    c = float(last_d[-1])
                    if c < best_cost - 1e-9:
                        best_cost, best_seq = c, list(placed)
                    continue
                bound = float(last_d[-1]) if placed else 0.0
                for m in range(M):
                    load = sum(P[j, m] for j in remaining)
                    tl = min(float(P[j, m + 1:].sum())
                             for j in remaining)
                    start_m = last_d[m] if placed else \
                        min(float(P[j, :m].sum()) for j in remaining)
                    bound = max(bound, start_m + load + tl)
                if bound >= best_cost - 1e-9:
                    continue
                branches = []
                for j in remaining:
                    d = [0.0] * M
                    for m in range(M):
                        ready = d[m - 1] if m > 0 else \
                            (last_d[0] if placed else 0.0)
                        fin = ready + P[j, m]
                        if m + 1 < M and placed:
                            fin = max(fin, last_d[m + 1])
                        d[m] = fin
                    branches.append((float(d[-1]), j, d))
                branches.sort(key=lambda x: -x[0])
                for _, j, d in branches:
                    stack.append((placed + (j,), d))
            optimal = not capped

        D = profile(best_seq)
        cmax = float(D[-1][-1])
        departure = np.zeros((J, M))
        start_m = np.zeros((J, M))
        blocked = 0.0
        for t, j in enumerate(best_seq):
            departure[j] = D[t]
            for m in range(M):
                ready = (D[t][m - 1] if m > 0
                         else (D[t - 1][0] if t > 0 else 0.0))
                start_m[j, m] = ready
                blocked += D[t][m] - (ready + P[j, m])
        fields = ["cmax", "sequence", "start", "departure",
                  "blockedTotal", "lowerBound", "optimal", "nodes"]
        row = {
            "cmax": num(cmax),
            "sequence": np.array([j + 1 for j in best_seq],
                                 dtype=float).reshape(1, -1),
            "start": start_m,
            "departure": departure,
            "blockedTotal": num(blocked),
            "lowerBound": num(lb),
            "optimal": H["logical_scalar"](bool(optimal)),
            "nodes": num(nodes),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cmax), info])

    return {"blockingflow": (
        blockingflow,
        "[cmax, info] = blockingflow(P)\n"
        "فلو‌شاپ انسدادی بدون بافر: P(j,m) زمان کار j روی ماشین m است "
        "و کاری که روی ماشین m تمام شود اما ماشین بعدی اشغال باشد، روی "
        "همان ماشین می‌ماند و آن را مسدود می‌کند. تا ۱۱ کار "
        "شاخه‌وکران دقیق روی توالی‌ها و پس از آن NEH با جست‌وجوی محلی "
        "درج. info توالی، آغاز و خروج هر عملیات، مجموع زمان انسداد، "
        "کران پایین و پرچم بهینگی را می‌دهد.\n"
        "مثال: [cmax, info] = blockingflow([2 10; 10 2; 3 3])",
        (1, 2), "جعبه‌ابزار مهندسی صنایع")}
