"""Phase 475: batch processing machine (batchsched).

batchsched(p, size, capacity, family): jobs are grouped into batches
on one batch machine (burn-in oven, autoclave); a batch's processing
time is the maximum p in it, the total size in a batch cannot exceed
capacity, and with the optional family vector a batch holds one
family only.  Minimises the makespan (sum of batch times).

Exact DP over job subsets for n <= 16 (the batch added always
contains the lowest uncovered job; work-capped, with the
heuristic standing if the cap is hit).  Beyond that: first-fit / best-fit
LPT heuristics plus job-move local search.  Lower bound:
max(max p, sum(size.*p)/capacity).
"""
import itertools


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
            raise EvalError(f"batchsched: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"batchsched: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel()

    def batchsched(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError("batchsched سه یا چهار ورودی می‌خواهد: "
                            "[cmax, info] = batchsched(p, size, "
                            "capacity, family)")
        p = vec(a[0], "p")
        size = vec(a[1], "size")
        cap = vec(a[2], "capacity")
        n = len(p)
        if len(size) != n or len(cap) != 1:
            raise EvalError("batchsched: p و size هم‌اندازه و capacity "
                            "اسکالر است")
        cap = float(cap[0])
        fam = vec(a[3], "family") if len(a) == 4 else np.ones(n)
        if len(fam) != n:
            raise EvalError("batchsched: family هم‌اندازهٔ p است")
        if np.any(p <= 0) or np.any(size <= 0) or cap <= 0:
            raise EvalError("batchsched: زمان، اندازه و ظرفیت مثبت‌اند")
        if np.any(size > cap):
            raise EvalError("batchsched: کاری بزرگ‌تر از ظرفیت دسته "
                            "جا نمی‌شود")
        if n > 500:
            raise EvalError("batchsched: حداکثر 500 کار پشتیبانی می‌شود")
        lb = float(max(p.max(), float(np.sum(size * p)) / cap))

        def heuristic(order, best_fit):
            batches = []  # [jobs, load, time, family]
            for j in order:
                choice = None
                for bi, b in enumerate(batches):
                    if b[3] != fam[j] or b[1] + size[j] > cap:
                        continue
                    if not best_fit:
                        choice = bi
                        break
                    waste = cap - b[1] - size[j]
                    if choice is None or waste < choice[0]:
                        choice = (waste, bi)
                if best_fit and choice is not None:
                    choice = choice[1]
                if choice is None:
                    batches.append([[j], size[j], p[j], fam[j]])
                else:
                    b = batches[choice]
                    b[0].append(j)
                    b[1] += size[j]
                    b[2] = max(b[2], p[j])
            return [b[0] for b in batches]

        def cost_of(batches):
            return sum(max(p[j] for j in b) for b in batches)

        orders = [
            list(np.argsort(-p, kind="stable")),
            list(np.argsort(-size, kind="stable")),
            list(np.argsort(-p / size, kind="stable")),
        ]
        best, best_cost = None, float("inf")
        for o in orders:
            for bf in (False, True):
                b = heuristic(o, bf)
                c = cost_of(b)
                if c < best_cost:
                    best_cost, best = c, [list(x) for x in b]
        # Move-one-job local search.
        improved = True
        rounds = 0
        while improved and rounds < 50:
            improved = False
            rounds += 1
            for bi in range(len(best)):
                for j in list(best[bi]):
                    for bj in range(len(best) + 1):
                        if bj == bi:
                            continue
                        cand = [list(x) for x in best]
                        cand[bi].remove(j)
                        if bj == len(best):
                            cand.append([j])
                        else:
                            if fam[j] != fam[cand[bj][0]] or \
                                    sum(size[x] for x in cand[bj]) \
                                    + size[j] > cap:
                                continue
                            cand[bj].append(j)
                        cand = [x for x in cand if x]
                        c = cost_of(cand)
                        if c < best_cost - 1e-9:
                            best, best_cost = cand, c
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break

        optimal = best_cost <= lb + 1e-9
        if n <= 16 and not optimal:
            # All feasible batches, via low-bit subset recurrences.
            size_all = 1 << n
            masks = np.arange(size_all)
            load = np.zeros(size_all)
            btime = np.zeros(size_all)
            fam_ok = np.ones(size_all, dtype=bool)
            for j in range(n):
                bit = (masks >> j) & 1
                load += bit * size[j]
                btime = np.maximum(btime, bit * p[j])
            for j in range(n):
                for k in range(j + 1, n):
                    if fam[j] != fam[k]:
                        fam_ok &= ~(((masks >> j) & 1).astype(bool)
                                    & ((masks >> k) & 1).astype(bool))
            feasible = [int(m) for m in masks[1:]
                        if load[m] <= cap and fam_ok[m]]
            by_job = [[] for _ in range(n)]
            for b in feasible:
                for j in range(n):
                    if b >> j & 1:
                        by_job[j].append(b)
            # DP over masks in increasing popcount; the batch added
            # always contains the lowest uncovered job, so each
            # partition is generated once.  Work-capped: on abort the
            # heuristic stands and optimal stays false.
            pop = np.zeros(size_all, dtype=np.int32)
            for j in range(n):
                pop += (masks >> j) & 1
            dp = np.full(size_all, np.inf)
            dp[0] = 0.0
            parent = np.full(size_all, -1, dtype=np.int64)
            work = 0
            aborted = False
            for s in range(n):
                if aborted:
                    break
                for mask in masks[pop == s]:
                    mask = int(mask)
                    if not np.isfinite(dp[mask]):
                        continue
                    i = next(j for j in range(n)
                             if not (mask >> j) & 1)
                    for b in by_job[i]:
                        work += 1
                        if work > 3_000_000:
                            aborted = True
                            break
                        if b & mask:
                            continue
                        tgt = mask | b
                        cand = dp[mask] + btime[b]
                        if cand < dp[tgt] - 1e-12:
                            dp[tgt] = cand
                            parent[tgt] = b
                    if aborted:
                        break
            if not aborted and np.isfinite(dp[size_all - 1]):
                chosen = []
                mask = size_all - 1
                while mask:
                    b = int(parent[mask])
                    chosen.append([j for j in range(n) if b >> j & 1])
                    mask &= ~b
                best = chosen
                best_cost = cost_of(best)
                optimal = True

        # Present batches longest-first.
        best.sort(key=lambda b: -max(p[j] for j in b))
        batch_id = np.zeros(n)
        batch_times = []
        batch_loads = []
        for bi, b in enumerate(best):
            batch_times.append(max(p[j] for j in b))
            batch_loads.append(sum(size[j] for j in b))
            for j in b:
                batch_id[j] = bi + 1
        cmax = float(sum(batch_times))
        fields = ["cmax", "batchId", "batchTimes", "batchLoads",
                  "nBatches", "lowerBound", "optimal"]
        row = {
            "cmax": num(cmax),
            "batchId": batch_id.reshape(1, -1),
            "batchTimes": np.array(batch_times).reshape(1, -1),
            "batchLoads": np.array(batch_loads).reshape(1, -1),
            "nBatches": num(len(best)),
            "lowerBound": num(lb),
            "optimal": H["logical_scalar"](bool(optimal)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cmax), info])

    return {"batchsched": (
        batchsched,
        "[cmax, info] = batchsched(p, size, capacity, family)\n"
        "ماشین دسته‌ای (کوره، اتوکلاو): کارها در دسته‌ها گروه می‌شوند، "
        "زمان هر دسته بیشینهٔ p کارهای آن است، جمع اندازه‌های دسته از "
        "capacity نمی‌گذرد و با بردار اختیاری family هر دسته فقط یک "
        "خانواده دارد. مجموع زمان دسته‌ها کمینه می‌شود: تا ۱۶ کار "
        "برنامه‌ریزی پویای دقیق روی زیرمجموعه‌ها و پس از آن "
        "ابتکاری FFLPT و BFLPT با جست‌وجوی محلی. info شمارهٔ دستهٔ هر "
        "کار، زمان و بار هر دسته، کران پایین و پرچم بهینگی را می‌دهد.\n"
        "مثال: [cmax, info] = batchsched([6 5 4 3], [2 2 2 2], 4)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
