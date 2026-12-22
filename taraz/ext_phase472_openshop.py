"""Phase 472: open shop scheduling (openshop).

openshop(P): P(j,m) is the processing time of job j on machine m;
every job must visit every machine exactly once, in any order, and a
job cannot be on two machines at once.  Minimises the makespan.

Solver: branch and bound over operation orderings with the classic
lower bound max(max row sum, max column sum) sharpened by remaining
work, exact up to 18 operations (node-capped); beyond that, dispatch
rules plus insertion local search on the priority list.  When the
heuristic meets the lower bound it is certified optimal.
"""
import random


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def openshop(it, a):
        if len(a) != 1:
            raise EvalError("openshop یک ورودی می‌خواهد: "
                            "[cmax, info] = openshop(P)")
        try:
            P = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("openshop: P باید عددی باشد") from None
        if P.ndim != 2 or P.size == 0 or not np.all(np.isfinite(P)):
            raise EvalError("openshop: P ماتریس عددی ناتهی و متناهی "
                            "است (کار×ماشین)")
        if np.any(P < 0):
            raise EvalError("openshop: زمان پردازش نامنفی است")
        J, M = P.shape
        if J * M > 600:
            raise EvalError("openshop: حداکثر 600 عملیات پشتیبانی "
                            "می‌شود")
        ops = [(j, m) for j in range(J) for m in range(M)
               if P[j, m] > 0]
        root_lb = float(max(P.sum(axis=1).max(), P.sum(axis=0).max()))

        def simulate(order):
            ready = [0.0] * J
            avail = [0.0] * M
            starts = {}
            cmax = 0.0
            for j, m in order:
                st = max(ready[j], avail[m])
                fin = st + P[j, m]
                starts[(j, m)] = st
                ready[j] = fin
                avail[m] = fin
                cmax = max(cmax, fin)
            return cmax, starts

        def dispatch(rule, rng=None):
            done = set()
            ready = [0.0] * J
            avail = [0.0] * M
            rem_job = [float(P[j].sum()) for j in range(J)]
            rem_mach = [float(P[:, m].sum()) for m in range(M)]
            order = []
            while len(order) < len(ops):
                cand = []
                for j, m in ops:
                    if (j, m) in done:
                        continue
                    st = max(ready[j], avail[m])
                    if rule == "lpt":
                        key = -P[j, m]
                    elif rule == "mwkr":
                        key = -rem_job[j]
                    elif rule == "bottleneck":
                        key = -(rem_job[j] + rem_mach[m])
                    else:
                        key = st
                    cand.append((key, st, j, m))
                cand.sort()
                if rng is not None and len(cand) > 1:
                    _, st, j, m = cand[rng.randrange(min(3, len(cand)))]
                else:
                    _, st, j, m = cand[0]
                fin = st + P[j, m]
                order.append((j, m))
                done.add((j, m))
                ready[j] = fin
                avail[m] = fin
                rem_job[j] -= P[j, m]
                rem_mach[m] -= P[j, m]
            return order

        best_order, best_cmax = None, float("inf")
        for rule in ("lpt", "mwkr", "bottleneck", "est"):
            o = dispatch(rule)
            c, _ = simulate(o)
            if c < best_cmax:
                best_cmax, best_order = c, list(o)
        rng = random.Random(472)
        for _ in range(200):
            o = dispatch("bottleneck", rng)
            c, _ = simulate(o)
            if c < best_cmax:
                best_cmax, best_order = c, list(o)
        # Insertion local search on the priority list.
        improved = True
        rounds = 0
        while improved and rounds < 30 and best_cmax > root_lb + 1e-9:
            improved = False
            rounds += 1
            n = len(best_order)
            for i in range(n):
                for k in range(n):
                    if i == k:
                        continue
                    cand = list(best_order)
                    op = cand.pop(i)
                    cand.insert(k, op)
                    c, _ = simulate(cand)
                    if c < best_cmax - 1e-9:
                        best_cmax, best_order = c, cand
                        improved = True
                        break
                if improved:
                    break

        optimal = best_cmax <= root_lb + 1e-9
        nodes = 0
        if len(ops) <= 18 and not optimal:
            # Iterative B&B.  State: frozenset of done ops is encoded
            # as a bitmask over the ops list.
            index = {op: i for i, op in enumerate(ops)}
            row_rem0 = [float(P[j].sum()) for j in range(J)]
            col_rem0 = [float(P[:, m].sum()) for m in range(M)]
            stack = [(0, [0.0] * J, [0.0] * M, row_rem0, col_rem0, [])]
            capped = False
            while stack:
                mask, ready, avail, rrem, crem, order = stack.pop()
                nodes += 1
                if nodes > 600000:
                    capped = True
                    break
                if len(order) == len(ops):
                    c = max(ready + avail)
                    if c < best_cmax - 1e-9:
                        best_cmax, best_order = c, list(order)
                    continue
                lb = 0.0
                for j in range(J):
                    lb = max(lb, ready[j] + rrem[j])
                for m in range(M):
                    lb = max(lb, avail[m] + crem[m])
                if lb >= best_cmax - 1e-9:
                    continue
                branches = []
                for j, m in ops:
                    if mask >> index[(j, m)] & 1:
                        continue
                    st = max(ready[j], avail[m])
                    branches.append((st + P[j, m], j, m))
                branches.sort(reverse=True)
                for _, j, m in branches:
                    st = max(ready[j], avail[m])
                    fin = st + P[j, m]
                    nr = list(ready); nr[j] = fin
                    na = list(avail); na[m] = fin
                    nrr = list(rrem); nrr[j] -= P[j, m]
                    ncr = list(crem); ncr[m] -= P[j, m]
                    stack.append((mask | (1 << index[(j, m)]),
                                  nr, na, nrr, ncr, order + [(j, m)]))
            optimal = not capped

        cmax, starts = simulate(best_order)
        start_m = np.zeros((J, M))
        finish_m = np.zeros((J, M))
        for j in range(J):
            for m in range(M):
                if P[j, m] > 0:
                    start_m[j, m] = starts[(j, m)]
                    finish_m[j, m] = starts[(j, m)] + P[j, m]
                else:
                    start_m[j, m] = finish_m[j, m] = 0.0
        fields = ["cmax", "start", "finish", "lowerBound", "gap",
                  "optimal", "nodes"]
        row = {
            "cmax": num(cmax),
            "start": start_m,
            "finish": finish_m,
            "lowerBound": num(root_lb),
            "gap": num(max(0.0, (cmax - root_lb) / cmax)
                       if cmax > 0 else 0.0),
            "optimal": H["logical_scalar"](bool(optimal)),
            "nodes": num(nodes),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cmax), info])

    return {"openshop": (
        openshop,
        "[cmax, info] = openshop(P)\n"
        "فروشگاه باز: P(j,m) زمان کار j روی ماشین m است؛ هر کار باید "
        "یک بار روی هر ماشین برود، به هر ترتیبی، و هم‌زمان روی دو "
        "ماشین نمی‌تواند باشد. زمان اتمام کل کمینه می‌شود: شاخه‌وکران "
        "دقیق تا ۱۸ عملیات و ابتکاری دیسپچ با جست‌وجوی محلی پس از آن. "
        "info آغاز و پایان هر عملیات، کران پایین کلاسیک (بیشینهٔ جمع "
        "سطرها و ستون‌ها)، شکاف و پرچم بهینگی را می‌دهد.\n"
        "مثال: [cmax, info] = openshop([3 2; 2 4; 1 3])",
        (1, 2), "جعبه‌ابزار مهندسی صنایع")}
