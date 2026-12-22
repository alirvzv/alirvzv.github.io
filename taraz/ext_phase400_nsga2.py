"""Phase 400: nsga2 -- NSGA-II multi-objective optimisation.

[X, F, exitflag, output] = nsga2(fun, nvars, lb, ub, opts) with
fun returning a vector of >= 2 objectives (all minimised).
Deb NSGA-II: fast nondominated sort, crowding distance,
binary tournament, simulated binary crossover, polynomial
mutation, elitist (mu+lambda) selection, unit-cube variables.
X/F rows are the final Pareto front sorted by F(:,1).
opts: PopSize (60), MaxIter (100 generations), Seed,
CrossoverProb (0.9), MutationProb (1/nvars), EtaC (15),
EtaM (20).  output carries popSize, nObj, frontSize."""

def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def _empty(v):
        if isinstance(v, str):
            return False
        arr = H["as_array"](v)
        return isinstance(arr, np.ndarray) and arr.size == 0

    def _opts(a, idx, name, allowed):
        rest = a[idx:]
        opts = {}
        if rest and isinstance(rest[0], StructArray):
            if len(rest) != 1 or rest[0].size != 1:
                raise EvalError(f"{name}: opts یک ساختار اسکالر است")
            opts = {k.lower(): v for k, v in rest[0].data[0][0].items()}
        elif rest:
            raw = H["name_value"](name, rest, allowed)
            opts = {k.lower(): v for k, v in raw.items()}
        unknown = set(opts) - {k.lower() for k in allowed}
        if unknown:
            raise EvalError(
                f"{name}: گزینهٔ ناشناخته: "
                + "، ".join(sorted(unknown))
                + "؛ گزینه‌ها " + " و ".join(allowed) + " اند")
        return opts

    def _int_opt(opts, key, default, lo, hi, name, label):
        if key not in opts:
            return default
        v = float(H["scalar"](opts[key]))
        if v != int(v) or not lo <= v <= hi:
            raise EvalError(
                f"{name}: {label} عدد صحیح میان {lo} و {hi} است")
        return int(v)

    def _float_opt(opts, key, default, lo, hi, name, label,
                   lo_open=False):
        if key not in opts:
            return default
        v = float(H["scalar"](opts[key]))
        bad = v <= lo if lo_open else v < lo
        if bad or v > hi or v != v:
            raise EvalError(f"{name}: {label} بیرون بازهٔ مجاز است")
        return v

    def _box(a, name):
        if len(a) < 4:
            raise EvalError(
                f"{name} چهار ورودی می‌خواهد: "
                f"[x, fval] = {name}(fun, nvars, lb, ub)")
        nf = float(H["scalar"](a[1]))
        if nf != int(nf) or not 1 <= nf <= 1000:
            raise EvalError(f"{name}: nvars عدد صحیح مثبت است")
        n = int(nf)
        bounds = []
        for idx, label in ((2, "lb"), (3, "ub")):
            if _empty(a[idx]):
                raise EvalError(
                    f"{name}: کران‌های متناهی lb و ub هر دو لازم‌اند")
            arr = H["as_array"](a[idx])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
                raise EvalError(f"{name}: {label} بردار حقیقی است")
            v = np.asarray(arr, dtype=float).ravel()
            if len(v) == 1:
                v = np.full(n, v[0])
            if len(v) != n:
                raise EvalError(
                    f"{name}: {label} باید {n} مؤلفه باشد")
            bounds.append(v)
        lb, ub = bounds
        if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
            raise EvalError(f"{name}: کران‌ها باید متناهی باشند")
        if np.any(lb >= ub):
            raise EvalError(f"{name}: هر مؤلفهٔ lb باید از ub کوچک‌تر باشد")
        return n, lb, ub

    def _make_f(it, fun, name, counter, vector=False):
        def f(v):
            counter[0] += 1
            if counter[0] > 2000000:
                raise EvalError(
                    f"{name}: شمار ارزیابی تابع از حد گذشت")
            if isinstance(fun, str):
                out = it.call_named(fun, [np.asarray(v, dtype=float)
                                          .reshape(-1, 1)], 1)
            else:
                try:
                    out = it.call_handle(
                        fun, [np.asarray(v, dtype=float)
                              .reshape(-1, 1)], 1)
                except AttributeError:
                    raise EvalError(
                        f"{name}: تابع دستگیرهٔ تابع (@f) است"
                    ) from None
            arr = H["as_array"](out)
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
                raise EvalError(
                    f"{name}: تابع باید بردار حقیقی برگرداند")
            vals = np.asarray(arr, dtype=float).ravel()
            if vector:
                if vals.size < 2:
                    raise EvalError(
                        f"{name}: تابع چندهدفه دست‌کم دو مقدار "
                        "برمی‌گرداند")
                if np.any(np.isnan(vals)):
                    raise EvalError(f"{name}: تابع NaN برگرداند")
                return vals
            if vals.size != 1:
                raise EvalError(
                    f"{name}: تابع باید اسکالر حقیقی برگرداند")
            val = float(vals[0])
            if val != val:
                raise EvalError(f"{name}: تابع NaN برگرداند")
            return val
        return f

    def _output(iters, counter, algo, msg, extra=None):
        fields = ["iterations", "funcCount", "algorithm", "message"]
        row = {"iterations": np.array([[float(iters)]]),
               "funcCount": np.array([[float(counter[0])]]),
               "algorithm": algo, "message": msg}
        if extra:
            for k, v in extra.items():
                fields.append(k)
                row[k] = np.array([[float(v)]])
        return StructArray(fields, [[row]])

    def _finish(it, x, fval, flag, output):
        return H["multi_out"](it, [
            np.asarray(x, dtype=float).reshape(1, -1),
            np.array([[float(fval)]]),
            np.array([[float(flag)]]), output])



    def nsga2(it, a):
        name = "nsga2"
        n, lb, ub = _box(a, name)
        opts = _opts(a, 4, name,
                     ["PopSize", "MaxIter", "Seed", "CrossoverProb",
                      "MutationProb", "EtaC", "EtaM"])
        pop = _int_opt(opts, "popsize", 60, 4, 10000, name, "PopSize")
        if pop % 2:
            pop += 1
        maxiter = _int_opt(opts, "maxiter", 100, 1, 1000000, name,
                           "MaxIter")
        seed = _int_opt(opts, "seed", 0, 0, 2 ** 31 - 1, name, "Seed")
        pc = _float_opt(opts, "crossoverprob", 0.9, 0.0, 1.0, name,
                        "CrossoverProb")
        pm = _float_opt(opts, "mutationprob", 1.0 / n, 0.0, 1.0,
                        name, "MutationProb")
        eta_c = _float_opt(opts, "etac", 15.0, 0.0, 1e6, name,
                           "EtaC", lo_open=True)
        eta_m = _float_opt(opts, "etam", 20.0, 0.0, 1e6, name,
                           "EtaM", lo_open=True)
        width = ub - lb
        counter = [0]
        f_real = _make_f(it, a[0], name, counter, vector=True)

        def eval_pop(U):
            rows = [f_real(lb + np.clip(u, 0.0, 1.0) * width)
                    for u in U]
            m = len(rows[0])
            if any(len(r) != m for r in rows):
                raise EvalError(
                    "nsga2: تابع باید همیشه شمار ثابتی هدف برگرداند")
            return np.array(rows)

        def nondominated_sort(F):
            # Fast nondominated sort (Deb): domination counts and
            # dominated sets, fronts peeled one by one.
            size = len(F)
            dominates = [[] for _ in range(size)]
            count = np.zeros(size, dtype=int)
            rank = np.zeros(size, dtype=int)
            for i in range(size):
                le = np.all(F <= F[i], axis=1)
                lt = np.any(F < F[i], axis=1)
                count[i] = int(np.sum(le & lt)) - 0
                ge = np.all(F >= F[i], axis=1)
                gt = np.any(F > F[i], axis=1)
                dominates[i] = list(np.flatnonzero(ge & gt))
            fronts = []
            current = [i for i in range(size) if count[i] == 0]
            r = 0
            while current:
                fronts.append(current)
                nxt = []
                for i in current:
                    rank[i] = r
                    for j in dominates[i]:
                        count[j] -= 1
                        if count[j] == 0:
                            nxt.append(j)
                current = nxt
                r += 1
            return fronts, rank

        def crowding(F, front):
            dist = np.zeros(len(front))
            if len(front) <= 2:
                return np.full(len(front), np.inf)
            for m in range(F.shape[1]):
                order = np.argsort(F[front, m])
                lo = F[front[order[0]], m]
                hi = F[front[order[-1]], m]
                dist[order[0]] = np.inf
                dist[order[-1]] = np.inf
                if hi > lo:
                    for k in range(1, len(front) - 1):
                        dist[order[k]] += (
                            F[front[order[k + 1]], m]
                            - F[front[order[k - 1]], m]) / (hi - lo)
            return dist

        def tournament(rank, crowd):
            i, j = rng.integers(0, pop, size=2)
            if rank[i] != rank[j]:
                return i if rank[i] < rank[j] else j
            return i if crowd[i] >= crowd[j] else j

        rng = np.random.default_rng(seed)
        U = rng.random((pop, n))
        F = eval_pop(U)
        for gen in range(1, maxiter + 1):
            fronts, rank = nondominated_sort(F)
            crowd = np.zeros(pop)
            for front in fronts:
                crowd[front] = crowding(F, front)
            children = np.empty_like(U)
            for c in range(0, pop, 2):
                p1 = U[tournament(rank, crowd)]
                p2 = U[tournament(rank, crowd)]
                child1, child2 = p1.copy(), p2.copy()
                if rng.random() < pc:
                    # Simulated binary crossover in unit cube.
                    u_rand = rng.random(n)
                    beta = np.where(
                        u_rand <= 0.5,
                        (2 * u_rand) ** (1 / (eta_c + 1)),
                        (1 / (2 - 2 * u_rand)) ** (1 / (eta_c + 1)))
                    do = rng.random(n) < 0.5
                    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
                    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
                    child1 = np.where(do, c1, p1)
                    child2 = np.where(do, c2, p2)
                for child in (child1, child2):
                    # Polynomial mutation, bounded to [0, 1].
                    mut = rng.random(n) < pm
                    if np.any(mut):
                        r = rng.random(n)
                        delta = np.where(
                            r < 0.5,
                            (2 * r) ** (1 / (eta_m + 1)) - 1,
                            1 - (2 - 2 * r) ** (1 / (eta_m + 1)))
                        # Full-width polynomial mutation (unit
                        # cube); clipping enforces the bounds.
                        child[mut] += delta[mut]
                children[c] = np.clip(child1, 0.0, 1.0)
                children[c + 1] = np.clip(child2, 0.0, 1.0)
            F_child = eval_pop(children)
            # Elitist (mu + lambda) environmental selection.
            U_all = np.vstack([U, children])
            F_all = np.vstack([F, F_child])
            fronts, _rank = nondominated_sort(F_all)
            chosen = []
            for front in fronts:
                if len(chosen) + len(front) <= pop:
                    chosen.extend(front)
                else:
                    dist = crowding(F_all, front)
                    order = np.argsort(-dist)
                    need = pop - len(chosen)
                    chosen.extend(
                        [front[i] for i in order[:need]])
                    break
            U, F = U_all[chosen], F_all[chosen]
        fronts, _rank = nondominated_sort(F)
        front = fronts[0]
        order = np.argsort(F[front, 0])
        front = [front[i] for i in order]
        output = _output(maxiter, counter,
                         "NSGA-II (Deb): SBX + polynomial mutation",
                         "همهٔ نسل‌ها انجام شد",
                         extra={"popSize": pop, "nObj": F.shape[1],
                                "frontSize": len(front)})
        return H["multi_out"](it, [
            lb + U[front] * width, F[front],
            np.array([[1.0]]), output])


    return {"nsga2": (
        nsga2,
        "[X, F, exitflag, output] = nsga2(fun, nvars, lb, ub, opts)\n"
        "بهینه‌سازی چندهدفهٔ NSGA-II: مرتب‌سازی نامغلوب سریع، فاصلهٔ ازدحام، تورنمنت دودویی، تقاطع SBX و جهش چندجمله‌ای با انتخاب نخبه‌گرا؛ X و F جبههٔ پارتوی نهایی مرتب‌شده بر F(:,1) اند. گزینه‌ها PopSize و MaxIter و Seed و CrossoverProb و MutationProb و EtaC و EtaM اند.\n"
        "مثال: [X, F] = nsga2(@(x) [x(1), (1-x(1))^2 + x(2)^2], 2, [0 -1], [1 1], 'Seed', 1, 'PopSize', 40, 'MaxIter', 50);",
        (-1, 4), "گراف و بهینه‌سازی")}
