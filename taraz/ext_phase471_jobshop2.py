"""Phase 471: job shop with sequence-dependent setups and transport.

jobshop2(route, proc, setup, transport): route(j,k) is the machine of
operation k of job j, proc(j,k) its processing time.  setup is
(J+1) x J: setup(1,j) is the initial setup for job j on a machine,
setup(i+1,j) the setup when job j follows job i on the same machine
(the setup occupies the machine).  transport(a,b) is the transfer
time from machine a to machine b, during which the job is unavailable
but both machines are free.

Solver: serial schedule generation over operation orderings (every
active schedule, hence an optimum, is generated), branch and bound
with job-chain and machine-load lower bounds for up to 20 operations
(node-capped), and a multi-rule dispatch + seeded GRASP heuristic
beyond that.  info.optimal is true only when the bound proof closed.
"""
import random


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"jobshop2: {what} باید عددی باشد") from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"jobshop2: {what} ماتریس عددی ناتهی و "
                            "متناهی است")
        return a

    def jobshop2(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError("jobshop2 دو تا چهار ورودی می‌خواهد: "
                            "[cmax, info] = jobshop2(route, proc, "
                            "setup, transport)")
        route = mat(a[0], "route")
        proc = mat(a[1], "proc")
        if route.shape != proc.shape:
            raise EvalError("jobshop2: route و proc هم‌اندازه‌اند "
                            "(کار×عملیات)")
        J, K = route.shape
        if np.any(proc < 0) or np.any(route < 1) \
                or np.any(route != np.round(route)):
            raise EvalError("jobshop2: شمارهٔ ماشین صحیح مثبت و زمان "
                            "پردازش نامنفی است")
        route = route.astype(int) - 1
        M = int(route.max()) + 1
        if J * K > 400:
            raise EvalError("jobshop2: حداکثر 400 عملیات پشتیبانی "
                            "می‌شود")
        setup = np.zeros((J + 1, J))
        if len(a) >= 3:
            setup = mat(a[2], "setup")
            if setup.shape != (J + 1, J):
                raise EvalError("jobshop2: setup اندازهٔ (J+1)×J دارد؛ "
                                "سطر نخست راه‌اندازی آغازین است")
            if np.any(setup < 0):
                raise EvalError("jobshop2: زمان راه‌اندازی نامنفی است")
        trans = np.zeros((M, M))
        if len(a) == 4:
            trans = mat(a[3], "transport")
            if trans.shape != (M, M):
                raise EvalError("jobshop2: transport اندازهٔ M×M دارد "
                                "(M شمار ماشین‌ها)")
            if np.any(trans < 0):
                raise EvalError("jobshop2: زمان حمل نامنفی است")
            np.fill_diagonal(trans, 0.0)

        # Remaining chain length per job from operation k (processing
        # plus the fixed transports between its remaining machines).
        chain = np.zeros((J, K + 1))
        for j in range(J):
            for k in range(K - 1, -1, -1):
                chain[j, k] = proc[j, k] + chain[j, k + 1]
                if k + 1 < K:
                    chain[j, k] += trans[route[j, k], route[j, k + 1]]
        transport_total = float(sum(
            trans[route[j, k], route[j, k + 1]]
            for j in range(J) for k in range(K - 1)))

        def simulate(order):
            """Earliest-start schedule for an operation ordering.

            order is a list of job indices; the t-th occurrence of j
            is its next operation.  Returns (cmax, starts dict)."""
            prog = [0] * J
            ready = [0.0] * J
            avail = [0.0] * M
            last = [0] * M
            starts = {}
            cmax = 0.0
            for j in order:
                k = prog[j]
                m = route[j, k]
                st = max(ready[j], avail[m] + setup[last[m], j])
                fin = st + proc[j, k]
                starts[(j, k)] = st
                avail[m] = fin
                last[m] = j + 1
                prog[j] += 1
                if k + 1 < K:
                    ready[j] = fin + trans[m, route[j, k + 1]]
                else:
                    ready[j] = fin
                    cmax = max(cmax, fin)
            return cmax, starts

        def dispatch(rule, rng=None):
            prog = [0] * J
            ready = [0.0] * J
            avail = [0.0] * M
            last = [0] * M
            order = []
            work_left = [float(proc[j].sum()) for j in range(J)]
            for _ in range(J * K):
                cand = []
                for j in range(J):
                    if prog[j] >= K:
                        continue
                    k = prog[j]
                    m = route[j, k]
                    st = max(ready[j], avail[m] + setup[last[m], j])
                    if rule == "mwkr":
                        key = -work_left[j]
                    elif rule == "mor":
                        key = -(K - k)
                    elif rule == "spt":
                        key = proc[j, k]
                    elif rule == "est":
                        key = st
                    else:  # setup-aware earliest finish
                        key = st + proc[j, k]
                    cand.append((key, st, j))
                cand.sort()
                if rng is not None and len(cand) > 1:
                    pick = cand[rng.randrange(min(3, len(cand)))]
                else:
                    pick = cand[0]
                _, st, j = pick
                k = prog[j]
                m = route[j, k]
                fin = st + proc[j, k]
                order.append(j)
                avail[m] = fin
                last[m] = j + 1
                prog[j] += 1
                work_left[j] -= proc[j, k]
                ready[j] = fin + (trans[m, route[j, k + 1]]
                                  if k + 1 < K else 0.0)
            return order

        best_order, best_cmax = None, float("inf")
        for rule in ("mwkr", "mor", "spt", "est", "eft"):
            o = dispatch(rule)
            c, _ = simulate(o)
            if c < best_cmax:
                best_cmax, best_order = c, o
        rng = random.Random(471)
        for _ in range(300 if J * K > 20 else 60):
            o = dispatch("eft", rng)
            c, _ = simulate(o)
            if c < best_cmax:
                best_cmax, best_order = c, o

        def lower_bound(prog, ready, avail, last):
            lb = 0.0
            for j in range(J):
                if prog[j] < K:
                    lb = max(lb, ready[j] + chain[j, prog[j]])
            for m in range(M):
                rem = [(j, k) for j in range(J)
                       for k in range(prog[j], K) if route[j, k] == m]
                if not rem:
                    continue
                work = sum(proc[j, k] for j, k in rem)
                # Every remaining operation on m pays a setup: the
                # first from the current last job, later ones from
                # some remaining job.
                su = 0.0
                jobs_on = sorted({j for j, _ in rem})
                for idx, (j, k) in enumerate(rem):
                    if idx == 0:
                        su += min(setup[last[m], jj] for jj in jobs_on)
                    else:
                        su += min(setup[p + 1, j] for p in jobs_on)
                lb = max(lb, avail[m] + work + su)
            return lb

        root_lb = lower_bound([0] * J, [0.0] * J, [0.0] * M, [0] * M)
        optimal = best_cmax <= root_lb + 1e-9
        nodes = 0
        if J * K <= 20 and not optimal:
            # Iterative branch and bound over eligible operations.
            stack = [([0] * J, [0.0] * J, [0.0] * M, [0] * M, [])]
            capped = False
            while stack:
                prog, ready, avail, last, order = stack.pop()
                nodes += 1
                if nodes > 400000:
                    capped = True
                    break
                if len(order) == J * K:
                    c = max(ready)
                    if c < best_cmax - 1e-9:
                        best_cmax, best_order = c, list(order)
                    continue
                if lower_bound(prog, ready, avail, last) \
                        >= best_cmax - 1e-9:
                    continue
                branches = []
                for j in range(J):
                    if prog[j] >= K:
                        continue
                    k = prog[j]
                    m = route[j, k]
                    st = max(ready[j], avail[m] + setup[last[m], j])
                    branches.append((st + proc[j, k], j))
                branches.sort(reverse=True)  # best pushed last
                for _, j in branches:
                    k = prog[j]
                    m = route[j, k]
                    st = max(ready[j], avail[m] + setup[last[m], j])
                    fin = st + proc[j, k]
                    np_ = list(prog); np_[j] += 1
                    nr = list(ready)
                    nr[j] = fin + (trans[m, route[j, k + 1]]
                                   if k + 1 < K else 0.0)
                    na = list(avail); na[m] = fin
                    nl = list(last); nl[m] = j + 1
                    stack.append((np_, nr, na, nl, order + [j]))
            optimal = not capped

        cmax, starts = simulate(best_order)
        start_m = np.zeros((J, K))
        finish_m = np.zeros((J, K))
        for (j, k), st in starts.items():
            start_m[j, k] = st
            finish_m[j, k] = st + proc[j, k]
        # Setup actually incurred, replaying machine sequences.
        setup_total = 0.0
        last = [0] * M
        prog = [0] * J
        for j in best_order:
            k = prog[j]; prog[j] += 1
            m = route[j, k]
            setup_total += setup[last[m], j]
            last[m] = j + 1

        fields = ["cmax", "start", "finish", "lowerBound", "gap",
                  "optimal", "nodes", "setupTotal", "transportTotal"]
        row = {
            "cmax": num(cmax),
            "start": start_m,
            "finish": finish_m,
            "lowerBound": num(root_lb),
            "gap": num(max(0.0, (cmax - root_lb) / cmax)
                       if cmax > 0 else 0.0),
            "optimal": H["logical_scalar"](bool(optimal)),
            "nodes": num(nodes),
            "setupTotal": num(setup_total),
            "transportTotal": num(transport_total),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cmax), info])

    return {"jobshop2": (
        jobshop2,
        "[cmax, info] = jobshop2(route, proc, setup, transport)\n"
        "کارگاه با راه‌اندازی وابسته به توالی و زمان حمل میان ماشین‌ها: "
        "route(j,k) ماشین عملیات k کار j و proc زمان آن است؛ setup "
        "اندازهٔ (J+1)×J است (سطر نخست راه‌اندازی آغازین، سطر i+1 "
        "راه‌اندازی کار j پس از کار i روی همان ماشین و ماشین را اشغال "
        "می‌کند و می‌تواند هم‌زمان با حمل کار انجام شود) و "
        "transport(a,b) زمان حمل از ماشین a به b است. "
        "حل با شاخه‌وکران روی ترتیب عملیات‌ها تا ۲۰ عملیات و "
        "ابتکاری چندقاعده‌ای پس از آن؛ info آغاز و پایان هر عملیات، "
        "کران پایین، شکاف و پرچم بهینگی را می‌دهد.\n"
        "مثال: [cmax, info] = jobshop2([1 2; 2 1], [3 2; 2 4], "
        "[1 1; 0 2; 3 0], [0 1; 1 0])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
