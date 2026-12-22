"""Phase 197: rcpspsched -- resource-constrained project scheduling
by priority-rule serial schedule generation, double justification
(forward-backward improvement) and optional biased-random restarts.
(The plain name rcpsp already exists in the core; this is the
rule/justification variant with cell-list predecessors.)"""
import heapq


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    RULES = ("lft", "lst", "mtslk", "grpw", "lpt", "spt")

    def _parse_pred(v, n):
        """Adjacency matrix A(i,j)~=0 (i before j), a predecessor
        matrix padded with 0 (cpm style), or a cell array of
        predecessor vectors -> (preds, succs) lists of sets."""
        preds = [set() for _ in range(n)]
        if isinstance(v, H["CellArray"]):
            items = v.flat_column_major()
            if len(items) != n:
                raise EvalError(
                    f"rcpspsched: فهرست پیش‌نیاز {n} خانه می‌خواهد")
            for j, cell in enumerate(items):
                if isinstance(cell, str):
                    raise EvalError("rcpspsched: پیش‌نیازها شماره‌اند")
                arr = np.asarray(H["as_array"](cell), dtype=float)
                for p in arr.ravel():
                    if p == 0:
                        continue
                    if p != int(p) or not 1 <= p <= n or p == j + 1:
                        raise EvalError(
                            f"rcpspsched: پیش‌نیاز {p:g} برای فعالیت "
                            f"{j+1} نامعتبر است")
                    preds[j].add(int(p) - 1)
        else:
            A = np.asarray(H["as_array"](v), dtype=float)
            if A.size == 0:
                pass
            elif A.shape == (n, n) and set(np.unique(A)) <= {0.0, 1.0}:
                for i in range(n):
                    for j in range(n):
                        if A[i, j]:
                            if i == j:
                                raise EvalError(
                                    "rcpspsched: فعالیت پیش‌نیاز خودش "
                                    "نمی‌شود")
                            preds[j].add(i)
            elif A.ndim == 2 and A.shape[0] == n:
                for j in range(n):
                    for p in A[j]:
                        if p == 0:
                            continue
                        if p != int(p) or not 1 <= p <= n or p == j + 1:
                            raise EvalError(
                                f"rcpspsched: پیش‌نیاز {p:g} برای "
                                f"فعالیت {j+1} نامعتبر است")
                        preds[j].add(int(p) - 1)
            else:
                raise EvalError(
                    "rcpspsched: pred ماتریس مجاورت NxN یا ماتریس "
                    "پیش‌نیاز (سطر هر فعالیت، 0 یعنی هیچ) یا سلول‌"
                    "آرایهٔ بردارهای پیش‌نیاز است")
        succs = [set() for _ in range(n)]
        for j in range(n):
            for p in preds[j]:
                succs[p].add(j)
        return preds, succs

    def rcpspsched(it, a):
        if len(a) < 4:
            raise EvalError("rcpspsched: rcpspsched(dur, pred, demand,"
                            " cap, 'Rule', 'lft')")
        dur = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
        n = dur.size
        if n == 0 or not np.isfinite(dur).all() or (dur < 0).any() \
                or np.any(dur != np.round(dur)):
            raise EvalError("rcpspsched: مدت‌ها عدد صحیح نامنفی‌اند "
                            "(0 یعنی مجازی)")
        dur = dur.astype(int)
        preds, succs = _parse_pred(a[1], n)
        demand = np.asarray(H["as_array"](a[2]), dtype=float)
        if demand.ndim == 1:
            demand = demand.reshape(n, 1) if demand.size == n \
                else demand.reshape(1, -1)
        if demand.shape[0] != n or demand.ndim != 2:
            raise EvalError(f"rcpspsched: demand ماتریس {n}xR است "
                            "(سطر هر فعالیت)")
        R = demand.shape[1]
        cap = np.asarray(H["as_array"](a[3]), dtype=float).ravel()
        if cap.size == 1 and R > 1:
            cap = np.full(R, cap[0])
        if cap.size != R:
            raise EvalError(f"rcpspsched: cap بردار {R} منبعی است")
        for nm, v in (("demand", demand), ("cap", cap)):
            if not np.isfinite(v).all() or (v < 0).any() or \
                    np.any(v != np.round(v)):
                raise EvalError(f"rcpspsched: {nm} صحیح نامنفی است")
        demand = demand.astype(int)
        cap = cap.astype(int)
        over = np.argwhere(demand > cap[None, :])
        if len(over):
            i, r = over[0]
            raise EvalError(
                f"rcpspsched: تقاضای فعالیت {i+1} از منبع {r+1} "
                f"({demand[i, r]}) از ظرفیت ({cap[r]}) بیشتر است؛ "
                "هرگز شدنی نیست")
        opts = H["name_value"]("rcpspsched", list(a[4:]),
                               ["Rule", "Justify", "Restarts", "Seed"])
        rule = "best"
        if "Rule" in opts:
            t = H["text_of"](opts["Rule"])
            if t is None or t.strip().lower() not in RULES + ("best",):
                raise EvalError("rcpspsched: Rule یکی از " +
                                " و ".join(RULES + ("best",)) + " است")
            rule = t.strip().lower()
        justify = True
        if "Justify" in opts:
            v = opts["Justify"]
            t = H["text_of"](v)
            justify = (t.strip().lower() in ("true", "on", "yes")) \
                if t is not None else H["scalar"](v) != 0
        restarts = int(H["scalar"](opts["Restarts"])) \
            if "Restarts" in opts else 0
        if restarts < 0 or restarts > 100000:
            raise EvalError("rcpspsched: Restarts میان 0 و 100000 است")
        seed = int(H["scalar"](opts["Seed"])) if "Seed" in opts else 1

        # topological order (cycle check) + CPM bounds
        indeg = [len(preds[j]) for j in range(n)]
        ready = [j for j in range(n) if indeg[j] == 0]
        heapq.heapify(ready)
        topo = []
        while ready:
            u = heapq.heappop(ready)
            topo.append(u)
            for v in succs[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(ready, v)
        if len(topo) < n:
            raise EvalError("rcpspsched: تقدم‌ها چرخه دارند")
        topo_pos = {u: k for k, u in enumerate(topo)}
        es = np.zeros(n, dtype=int)
        for u in topo:
            for v in succs[u]:
                es[v] = max(es[v], es[u] + dur[u])
        cpm = int(max(es + dur)) if n else 0
        lf = np.full(n, cpm, dtype=int)
        for u in reversed(topo):
            for v in succs[u]:
                lf[u] = min(lf[u], lf[v] - dur[v])
        ls = lf - dur
        # rank positional weight: own + all successors' durations
        grpw = np.zeros(n)
        for u in reversed(topo):
            seen, stack = set(), list(succs[u])
            while stack:
                w = stack.pop()
                if w not in seen:
                    seen.add(w)
                    stack.extend(succs[w])
            grpw[u] = dur[u] + sum(dur[w] for w in seen)
        prio = {
            "lft": lf.astype(float), "lst": ls.astype(float),
            "mtslk": (ls - es).astype(float), "grpw": -grpw,
            "lpt": -dur.astype(float), "spt": dur.astype(float),
        }   # smaller = scheduled first

        horizon = int(dur.sum()) + 1

        def earliest(u, est, profile):
            t = est
            while True:
                ok = True
                for tt in range(t, t + dur[u]):
                    if np.any(profile[tt] + demand[u] > cap):
                        t = tt + 1
                        ok = False
                        break
                if ok:
                    return t

        def serial_sgs(order_key, rng=None):
            """order_key: priority array (smaller first).  With rng,
            biased-random choice among eligible activities with
            probability proportional to 1/rank (regret bias)."""
            start = np.full(n, -1, dtype=int)
            profile = np.zeros((horizon + int(dur.max(initial=0)), R),
                               dtype=int)
            done = [False] * n
            for _ in range(n):
                eligible = [j for j in range(n) if not done[j] and
                            all(done[p] for p in preds[j])]
                eligible.sort(key=lambda j: (order_key[j], j))
                if rng is not None and len(eligible) > 1:
                    w = 1.0 / np.arange(1, len(eligible) + 1)
                    u = eligible[rng.choice(len(eligible),
                                            p=w / w.sum())]
                else:
                    u = eligible[0]
                est = max([start[p] + dur[p] for p in preds[u]],
                          default=0)
                t = earliest(u, est, profile)
                start[u] = t
                profile[t:t + dur[u]] += demand[u]
                done[u] = True
            return start

        def justify_pass(start):
            """Double justification: a backward pass right-shifts
            activities (decreasing finish) within the current
            makespan, a forward pass left-shifts them again; each
            pass places activities one by one against the profile
            of those already placed in that pass, so feasibility is
            kept.  Repeat while the makespan improves."""
            def latest(u, lst_start, profile):
                t = lst_start
                while t > 0:
                    bad = [tt for tt in range(t, t + dur[u])
                           if np.any(profile[tt] + demand[u] > cap)]
                    if not bad:
                        return t
                    # any window covering min(bad) is infeasible;
                    # latest start whose window ends before it
                    t = min(bad) - dur[u]
                return max(t, 0)

            start = start.copy()
            for _ in range(50):
                ms = int(max(start + dur))
                # backward pass
                new = np.full(n, -1, dtype=int)
                prof = np.zeros((horizon + int(dur.max(initial=0)), R),
                                dtype=int)
                for u in sorted(range(n),
                                key=lambda j: (-(start[j] + dur[j]), -topo_pos[j])):
                    deadline = min([new[v] for v in succs[u]
                                    if new[v] >= 0], default=ms)
                    t = latest(u, deadline - dur[u], prof)
                    new[u] = t
                    prof[t:t + dur[u]] += demand[u]
                start = new
                # forward pass
                new = np.full(n, -1, dtype=int)
                prof = np.zeros((horizon + int(dur.max(initial=0)), R),
                                dtype=int)
                for u in sorted(range(n),
                                key=lambda j: (start[j],
                                               topo_pos[j])):
                    est = max([new[p] + dur[p] for p in preds[u]
                               if new[p] >= 0], default=0)
                    t = earliest(u, est, prof)
                    new[u] = t
                    prof[t:t + dur[u]] += demand[u]
                start = new
                if int(max(start + dur)) >= ms:
                    break
            return start

        def evaluate(start):
            if justify:
                start = justify_pass(start)
            return start, int(max(start + dur)) if n else 0

        candidates = []
        rules_try = RULES if rule == "best" else (rule,)
        for r in rules_try:
            s, ms = evaluate(serial_sgs(prio[r]))
            candidates.append((ms, r, s))
        if restarts:
            rng = np.random.default_rng(seed)
            base = prio["lft"] if rule == "best" else prio[rule]
            for _ in range(restarts):
                s, ms = evaluate(serial_sgs(base, rng=rng))
                candidates.append((ms, "random", s))
        ms, used_rule, start = min(candidates, key=lambda c: c[0])
        profile = np.zeros((ms, R), dtype=float)
        for j in range(n):
            profile[start[j]:start[j] + dur[j]] += demand[j]
        res_bound = 0
        for r in range(R):
            if cap[r] > 0:
                work = int((dur * demand[:, r]).sum())
                res_bound = max(res_bound, -(-work // int(cap[r])))
        info = H["StructArray"](
            ["Rule", "CpmBound", "ResourceBound", "LowerBound",
             "Finish"],
            [[{"Rule": used_rule,
               "CpmBound": np.array([[float(cpm)]]),
               "ResourceBound": np.array([[float(res_bound)]]),
               "LowerBound": np.array([[float(max(cpm, res_bound))]]),
               "Finish": (start + dur).reshape(1, -1).astype(float)}]])
        return H["multi_out"](it, [
            start.reshape(1, -1).astype(float),
            np.array([[float(ms)]]), profile, info])

    cat = "جعبه‌ابزار مهندسی صنایع"
    return {
        "rcpspsched": (rcpspsched,
            "[start, makespan, profile, info] = rcpspsched(dur, pred, demand, cap, 'Rule', 'lft', 'Restarts', k)\n"
            "زمان‌بندی پروژه با منابع محدود: dur مدت صحیح فعالیت‌ها (0 مجازی)، pred ماتریس مجاورت تقدم (pred(i,j)=1 یعنی i پیش از j) یا ماتریس پیش‌نیاز سطری با 0 یا سلول‌آرایهٔ بردارهای پیش‌نیاز، demand تقاضای هر فعالیت از هر منبع و cap ظرفیت منبع‌ها. تولید سریالی با قاعدهٔ اولویت Rule یکی از 'lft' و 'lst' و 'mtslk' و 'grpw' و 'lpt' و 'spt' و 'best' (پیش‌فرض: هر شش) و سپس justification دوطرفه ('Justify',false خاموشش می‌کند)؛ 'Restarts' نمونه‌گیری تصادفی سوگیرانهٔ اضافه با 'Seed' قطعی است. start شروع هر فعالیت، profile مصرف منبع در هر واحد زمان و info قاعدهٔ برنده و کران پایین CPM و منابع است. ابتکاری است، دقیق نیست.\n"
            "مثال: [start, makespan] = rcpspsched([2 2 3 1], [0; 0; 1; 2], [2; 2; 1; 1], 3)",
            (-1, 4), cat),
    }
