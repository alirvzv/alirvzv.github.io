"""Phase 924: instruction list scheduling (insnsched).

deps(i,j)=1 means instruction j may start only after i finishes
(start_i + latency_i).  Priority is the critical-path height
(longest latency-weighted path from the instruction to a sink,
its own latency included), ties by lower index.  Each cycle,
ready instructions (all predecessors finished) are issued in
priority order up to the issue width.  A dependency cycle is an
explicit error.  Outputs start times (0-based cycles), the
makespan and the critical-path length (a lower bound).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"insnsched: {name} عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"insnsched: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"insnsched: {name} ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"insnsched: {name} متناهی است")
        return arr

    def insnsched(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "insnsched دو یا سه ورودی می‌خواهد: [starts, info] = "
                "insnsched(deps, latencies, width)")
        deps = matrix(a[0], "deps")
        n = deps.shape[0]
        if deps.shape[1] != n:
            raise EvalError("insnsched: deps مربعی است")
        if n > 2000:
            raise EvalError("insnsched: دستورها بیش از اندازه‌اند")
        if not np.all((deps == 0) | (deps == 1)):
            raise EvalError("insnsched: deps فقط ۰ و ۱ دارد")
        if np.any(np.diag(deps) != 0):
            raise EvalError(
                "insnsched: دستور به خودش وابسته نیست (قطر صفر)")
        lat = matrix(a[1], "latencies")
        if min(lat.shape) != 1 or lat.size != n:
            raise EvalError(
                "insnsched: latencies برداری هم‌طول دستورهاست")
        lat = lat.ravel()
        if np.any(lat < 1) or np.any(lat != np.floor(lat)):
            raise EvalError(
                "insnsched: تأخیرها عدد صحیح مثبت‌اند")
        lat = [int(v) for v in lat]
        width = n
        if len(a) == 3:
            w = matrix(a[2], "width")
            if w.size != 1 or float(w.ravel()[0]) != int(
                    float(w.ravel()[0])):
                raise EvalError("insnsched: width عدد صحیح است")
            width = int(float(w.ravel()[0]))
            if not 1 <= width <= 10000:
                raise EvalError("insnsched: width مثبت است")
        preds = [[i for i in range(n) if deps[i, j]] for j in range(n)]
        succs = [[j for j in range(n) if deps[i, j]] for i in range(n)]
        # Topological order (Kahn); a leftover means a cycle.
        indeg = [len(preds[i]) for i in range(n)]
        ready = [i for i in range(n) if indeg[i] == 0]
        topo = []
        while ready:
            u = ready.pop()
            topo.append(u)
            for v in succs[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
        if len(topo) != n:
            raise EvalError(
                "insnsched: گراف وابستگی چرخه دارد و زمان‌بندی "
                "ممکن نیست")
        height = [0] * n
        for u in reversed(topo):
            height[u] = lat[u] + max(
                (height[v] for v in succs[u]), default=0)
        critical = max(height)
        starts = [None] * n
        finish = [0] * n
        scheduled = 0
        cycle = 0
        cap = sum(lat) + n + 1
        while scheduled < n:
            if cycle > cap:
                raise EvalError(
                    "insnsched: زمان‌بندی به سقف چرخه رسید")
            issuable = [i for i in range(n)
                        if starts[i] is None and all(
                            starts[p] is not None
                            and finish[p] <= cycle for p in preds[i])]
            issuable.sort(key=lambda i: (-height[i], i))
            for i in issuable[:width]:
                starts[i] = cycle
                finish[i] = cycle + lat[i]
                scheduled += 1
            cycle += 1
        makespan = max(finish)
        order = sorted(range(n), key=lambda i: (starts[i], i))
        fields = ["starts", "finish", "order", "makespan",
                  "criticalPath", "height", "width", "n"]
        row = {
            "starts": np.array([starts], dtype=float),
            "finish": np.array([finish], dtype=float),
            "order": np.array([[i + 1 for i in order]], dtype=float),
            "makespan": num(makespan),
            "criticalPath": num(critical),
            "height": np.array([height], dtype=float),
            "width": num(width),
            "n": num(n),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([starts], dtype=float), info])

    return {
        "insnsched": (
            insnsched,
            "[starts, info] = insnsched(deps, latencies, width)\n"
            "زمان‌بندی فهرستی دستورها: deps(i,j)=1 یعنی دستور j "
            "پس از پایان i آغاز می‌شود. اولویت ارتفاع مسیر بحرانی "
            "است (بلندترین مسیر وزن‌دار با تأخیر تا خروجی) و در "
            "هر چرخه دستورهای آماده تا سقف پهنای صدور width به "
            "ترتیب اولویت صادر می‌شوند. زمان آغاز هر دستور "
            "(چرخهٔ صفرمبنا)، طول کل و طول مسیر بحرانی به‌عنوان "
            "کران پایین برمی‌گردد؛ چرخه در وابستگی خطای صریح است.\n"
            "مثال: [starts, info] = insnsched("
            "[0 0 1;0 0 1;0 0 0], [2 1 1], 2)",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
