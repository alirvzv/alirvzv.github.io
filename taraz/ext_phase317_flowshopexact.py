"""Phase 317: exact permutation flow-shop by branch and bound.

flowshopneh / flowshopcds (phase 223) are heuristics; this proves
the optimum.  Depth-first branch and bound over job sequences:
the incumbent comes from NEH plus insertion local search, and a
partial sequence is pruned by the machine-based lower bound

    LB = max_k [ C_k(partial) + sum_{j unscheduled} p(j,k)
                 + min_{j unscheduled} tail(j,k) ],

tail(j,k) = sum_{k'>k} p(j,k'), C_k the completion of the partial
sequence on machine k.  The bound is admissible (the last job
through machine k still needs its downstream processing), so the
returned makespan is optimal; info.nodes counts explored nodes
and info.lowerBound the root bound, hence the optimality gap of
the NEH incumbent is visible.  n is capped at 14 jobs: beyond
that the proof can explode and a heuristic is the honest tool.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def makespan(P, seq):
        m = P.shape[1]
        C = np.zeros(m)
        for j in seq:
            C[0] += P[j, 0]
            for k in range(1, m):
                C[k] = max(C[k], C[k - 1]) + P[j, k]
        return C

    def flowshopexact(it, a):
        if len(a) != 1:
            raise EvalError(
                "flowshopexact یک ورودی می‌خواهد: "
                "[seq, cmax, info] = flowshopexact(P)")
        try:
            P = H["as_array"](a[0])
        except EvalError:
            raise EvalError("flowshopexact: P باید ماتریس عددی باشد")
        if isinstance(P, str) or P.dtype == object:
            raise EvalError("flowshopexact: P باید ماتریس عددی باشد")
        P = np.asarray(P, dtype=float)
        if P.ndim != 2 or P.size == 0:
            raise EvalError(
                "flowshopexact: P ماتریس دوبعدی ناتهی می‌خواهد، "
                "سطرها کار و ستون‌ها ماشین")
        if not np.all(np.isfinite(P)):
            raise EvalError("flowshopexact: P مقدار نامتناهی یا NaN دارد")
        if np.any(P < 0):
            raise EvalError("flowshopexact: زمان پردازش منفی نمی‌شود")
        n, m = P.shape
        if n > 14:
            raise EvalError(
                f"flowshopexact: اثبات بهینه برای {n} کار می‌تواند "
                "منفجر شود؛ سقف 14 کار است و برای بزرگ‌تر "
                "flowshopneh ابتکار درست است")
        # NEH incumbent.
        order = list(np.argsort(-P.sum(axis=1), kind="stable"))
        seq = [order[0]]
        for j in order[1:]:
            best_pos, best_val = 0, None
            for pos in range(len(seq) + 1):
                cand = seq[:pos] + [j] + seq[pos:]
                v = makespan(P, cand)[-1]
                if best_val is None or v < best_val - 1e-12:
                    best_pos, best_val = pos, v
            seq = seq[:best_pos] + [j] + seq[best_pos:]
        # Insertion local search on the incumbent.
        improved = True
        while improved:
            improved = False
            cur = makespan(P, seq)[-1]
            for i in range(n):
                rest = seq[:i] + seq[i + 1:]
                for pos in range(n):
                    cand = rest[:pos] + [seq[i]] + rest[pos:]
                    if makespan(P, cand)[-1] < cur - 1e-12:
                        seq, improved = cand, True
                        break
                if improved:
                    break
        best = [seq[:], float(makespan(P, seq)[-1])]
        neh_cmax = best[1]
        tail = np.zeros((n, m))
        for k in range(m - 2, -1, -1):
            tail[:, k] = tail[:, k + 1] + P[:, k + 1]
        nodes = [0]

        def bound(partial, rest):
            C = makespan(P, partial)
            if not rest:
                return C[-1]
            lb = 0.0
            for k in range(m):
                v = (C[k] + P[rest, k].sum()
                     + tail[rest, k].min())
                lb = max(lb, v)
            return lb

        root_lb = float(bound([], list(range(n))))

        def dfs(partial, rest):
            nodes[0] += 1
            if not rest:
                v = float(makespan(P, partial)[-1])
                if v < best[1] - 1e-12:
                    best[0], best[1] = partial[:], v
                return
            # Try promising jobs first (shortest total time last
            # is a cheap, effective dive order here).
            for j in sorted(rest, key=lambda j: -P[j].sum()):
                cand = partial + [j]
                rem = [x for x in rest if x != j]
                if bound(cand, rem) < best[1] - 1e-9:
                    dfs(cand, rem)

        dfs([], list(range(n)))
        Cmat = np.zeros((n, m))
        C = np.zeros(m)
        for i, j in enumerate(best[0]):
            C[0] += P[j, 0]
            for k in range(1, m):
                C[k] = max(C[k], C[k - 1]) + P[j, k]
            Cmat[i] = C
        info = H["StructArray"](
            ["completion", "nodes", "lowerBound", "nehCmax",
             "optimal"],
            [[{"completion": Cmat,
               "nodes": np.array([[float(nodes[0])]]),
               "lowerBound": np.array([[root_lb]]),
               "nehCmax": np.array([[neh_cmax]]),
               "optimal": H["logical_scalar"](True)}]])
        return H["multi_out"](
            it, [np.array([[float(j + 1) for j in best[0]]]),
                 np.array([[best[1]]]), info])

    help_text = (
        "[seq, cmax, info] = flowshopexact(P)\n"
        "زمان‌بندی دقیق flowshop جایگشتی با شاخه و کران: P ماتریس "
        "زمان پردازش است، سطرها کار و ستون‌ها ماشین به ترتیب عبور، "
        "و همهٔ کارها روی همهٔ ماشین‌ها با یک ترتیب یکسان می‌روند. "
        "برخلاف flowshopneh و flowshopcds که ابتکارند، اینجا بهینه "
        "اثبات می‌شود: جواب آغازین از NEH و جست‌وجوی محلی درج "
        "می‌آید و هر توالی جزئی با کران پایین ماشینی هرس می‌شود "
        "(تکمیل توالی جزئی روی ماشین k به‌علاوهٔ مجموع پردازش "
        "کارهای مانده روی k به‌علاوهٔ کمینهٔ دم پایین‌دستی آن‌ها). "
        "seq ترتیب بهینهٔ کارها و cmax کمینهٔ زمان اتمام کل است؛ "
        "info.completion ماتریس زمان تکمیل در ترتیب seq، "
        "info.nodes شمار گره‌های کاویده، info.lowerBound کران "
        "ریشه و info.nehCmax مقدار ابتکار آغازین است تا فاصلهٔ "
        "بهینگی آن دیده شود. سقف 14 کار است؛ بزرگ‌تر از آن "
        "flowshopneh ابزار درست است. خروجی تکی همان seq است.\n"
        "مثال: [seq, cmax] = flowshopexact([3 2 4; 2 4 1; 4 1 3; "
        "1 3 2])")
    return {"flowshopexact": (flowshopexact, help_text, (1, 3),
                              "جعبه‌ابزار مهندسی صنایع")}
