"""Phase 397: tabusearch -- tabu search for symmetric TSP.

[tour, cost, exitflag, output] = tabusearch(D, opts) with D the
symmetric distance matrix.  Nearest-neighbour start (Seed 0) or
random start (Seed > 0), then best admissible 2-opt reversal
each iteration; removed edges are tabu for TabuTenure
iterations, aspiration overrides tabu when a move beats the
best tour ever seen.  Delta matrix is fully vectorised.
opts: MaxIter (100*n), Seed, TabuTenure (max(7, n/2)).
tour is a row permutation starting at city 1;
output.initialCost is the construction cost."""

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


    def tabusearch(it, a):
        name = "tabusearch"
        if len(a) < 1:
            raise EvalError(
                "tabusearch ماتریس فاصله می‌خواهد: "
                "[tour, cost] = tabusearch(D)")
        arr = H["as_array"](a[0])
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError("tabusearch: D ماتریس حقیقی است")
        D = np.asarray(arr, dtype=float)
        if D.ndim != 2 or D.shape[0] != D.shape[1]:
            raise EvalError("tabusearch: D ماتریس مربعی است")
        n = D.shape[0]
        if not 3 <= n <= 500:
            raise EvalError(
                "tabusearch: شمار شهرها میان 3 و 500 است")
        if not np.all(np.isfinite(D)):
            raise EvalError("tabusearch: فاصله‌ها متناهی‌اند")
        scale = max(1.0, float(np.max(np.abs(D))))
        if np.max(np.abs(D - D.T)) > 1e-9 * scale:
            raise EvalError(
                "tabusearch: D باید متقارن باشد (TSP متقارن)")
        if np.min(D - np.diag(np.diag(D))) < -1e-12 * scale:
            raise EvalError("tabusearch: فاصلهٔ منفی نیست")
        D = D.copy()
        np.fill_diagonal(D, 0.0)
        opts = _opts(a, 1, name, ["MaxIter", "Seed", "TabuTenure"])
        maxiter = _int_opt(opts, "maxiter", 100 * n, 1, 10000000,
                           name, "MaxIter")
        seed = _int_opt(opts, "seed", 0, 0, 2 ** 31 - 1, name, "Seed")
        tenure = _int_opt(opts, "tabutenure", max(7, n // 2), 1,
                          100000, name, "TabuTenure")
        rng = np.random.default_rng(seed)

        def tour_cost(t):
            return float(np.sum(D[t, np.roll(t, -1)]))

        if seed == 0:
            # Nearest-neighbour construction from city 1.
            tour = [0]
            left = set(range(1, n))
            while left:
                nxt = min(left, key=lambda c: (D[tour[-1], c], c))
                tour.append(nxt)
                left.discard(nxt)
            tour = np.array(tour)
        else:
            tour = np.concatenate(
                ([0], rng.permutation(np.arange(1, n))))
        cost = tour_cost(tour)
        initial_cost = cost
        best_tour, best_cost = tour.copy(), cost
        # Edge tabu: tabu_until[u, v] = iteration until which adding
        # edge (u, v) back is forbidden (aspiration overrides when
        # the move beats the best tour ever seen).
        tabu_until = np.zeros((n, n), dtype=int)
        counter = [0]
        flag = 0
        iters = 0
        idx = np.arange(n)
        for gen in range(1, maxiter + 1):
            iters = gen
            prev = np.roll(tour, 1)
            nxt = np.roll(tour, -1)
            # delta[i, j]: reversing tour[i..j] (1 <= i < j <= n-1)
            # swaps edges (prev[i], tour[i]), (tour[j], nxt[j]) for
            # (prev[i], tour[j]), (tour[i], nxt[j]).
            delta = (D[prev[:, None], tour[None, :]]
                     + D[tour[:, None], nxt[None, :]]
                     - D[prev, tour][:, None]
                     - D[tour, nxt][None, :])
            tabu = (np.maximum(
                tabu_until[prev[:, None], tour[None, :]],
                tabu_until[tour[:, None], nxt[None, :]]) >= gen)
            admissible = np.ones((n, n), dtype=bool)
            admissible[idx[:, None] >= idx[None, :]] = False
            admissible[0, :] = False
            admissible[1, n - 1] = False   # whole-tour reversal
            counter[0] += int(np.sum(admissible))
            allowed = admissible & (
                ~tabu | (cost + delta < best_cost - 1e-12))
            if not np.any(allowed):
                flag = 1
                break
            masked = np.where(allowed, delta, np.inf)
            i, j = np.unravel_index(int(np.argmin(masked)), (n, n))
            removed = [(prev[i], tour[i]), (tour[j], nxt[j])]
            tour[i:j + 1] = tour[i:j + 1][::-1]
            cost = tour_cost(tour)
            for u, v in removed:
                tabu_until[u, v] = tabu_until[v, u] = gen + tenure
            if cost < best_cost - 1e-12:
                best_tour, best_cost = tour.copy(), cost
        output = _output(iters, counter,
                         "tabu search, 2-opt neighbourhood, "
                         "edge tabu + aspiration",
                         "همهٔ حرکت‌ها تابو شدند" if flag
                         else "به MaxIter رسید",
                         extra={"initialCost": initial_cost})
        return H["multi_out"](it, [
            (best_tour + 1).reshape(1, -1).astype(float),
            np.array([[best_cost]]), np.array([[float(flag)]]),
            output])


    return {"tabusearch": (
        tabusearch,
        "[tour, cost, exitflag, output] = tabusearch(D, opts)\n"
        "جست‌وجوی تابو برای فروشندهٔ دوره‌گرد متقارن: آغاز نزدیک‌ترین همسایه، حرکت 2-opt برداری‌شده، تابوی یال با دورهٔ TabuTenure و معیار آرزو؛ گزینه‌ها MaxIter و Seed و TabuTenure اند و tour از شهر 1 آغاز می‌شود.\n"
        "مثال: [tour, cost] = tabusearch([0 2 9 10; 2 0 6 4; 9 6 0 8; 10 4 8 0]);",
        (-1, 4), "گراف و بهینه‌سازی")}
