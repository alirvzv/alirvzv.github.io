"""Phase 399: grasp -- GRASP for 0/1 knapsack.

[x, value, exitflag, output] = grasp(values, weights, capacity,
opts).  Repeated randomised-greedy construction (restricted
candidate list by value/weight ratio, Alpha 0 = pure greedy,
1 = fully random) followed by best-improvement add / 1-1 swap
local search; the best local optimum over MaxIter
constructions wins.  opts: MaxIter (200), Seed, Alpha (0.3).
x is a binary row; output.totalWeight <= capacity."""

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


    def grasp(it, a):
        name = "grasp"
        if len(a) < 3:
            raise EvalError(
                "grasp سه ورودی می‌خواهد: "
                "[x, value] = grasp(values, weights, capacity)")
        vecs = []
        for idx, label in ((0, "values"), (1, "weights")):
            arr = H["as_array"](a[idx])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
                raise EvalError(f"grasp: {label} بردار حقیقی است")
            vecs.append(np.asarray(arr, dtype=float).ravel())
        values, weights = vecs
        n = len(values)
        if n == 0 or len(weights) != n or n > 2000:
            raise EvalError(
                "grasp: values و weights هم‌اندازه و ناتهی‌اند "
                "(حداکثر 2000 قلم)")
        if not (np.all(np.isfinite(values))
                and np.all(np.isfinite(weights))):
            raise EvalError("grasp: مقادیر متناهی‌اند")
        if np.any(weights <= 0):
            raise EvalError("grasp: وزن‌ها مثبت‌اند")
        capacity = float(H["scalar"](a[2]))
        if capacity < 0 or capacity != capacity:
            raise EvalError("grasp: ظرفیت نامنفی است")
        opts = _opts(a, 3, name, ["MaxIter", "Seed", "Alpha"])
        maxiter = _int_opt(opts, "maxiter", 200, 1, 10000000, name,
                           "MaxIter")
        seed = _int_opt(opts, "seed", 0, 0, 2 ** 31 - 1, name, "Seed")
        alpha = _float_opt(opts, "alpha", 0.3, 0.0, 1.0, name,
                           "Alpha")
        rng = np.random.default_rng(seed)
        ratio = values / weights

        def construct():
            # Randomised greedy: restricted candidate list of items
            # whose value/weight ratio is within Alpha of the best
            # fitting ratio (Alpha 0 = pure greedy, 1 = random).
            chosen = np.zeros(n, dtype=bool)
            room = capacity
            while True:
                fit = (~chosen) & (weights <= room) & (values > 0)
                if not np.any(fit):
                    return chosen
                r = np.where(fit, ratio, -np.inf)
                rmax = np.max(r)
                rmin = np.min(r[fit])
                rcl = np.flatnonzero(
                    fit & (ratio >= rmax - alpha * (rmax - rmin)))
                pick = int(rcl[rng.integers(0, len(rcl))])
                chosen[pick] = True
                room -= weights[pick]

        def local_search(chosen):
            # Best-improvement add / 1-1 swap / drop until locally
            # optimal.  Swap gains are one vectorised matrix.
            chosen = chosen.copy()
            while True:
                room = capacity - float(np.sum(weights[chosen]))
                gain_add = np.where(
                    (~chosen) & (weights <= room), values, -np.inf)
                j_add = int(np.argmax(gain_add))
                best_gain = gain_add[j_add]
                move = ("add", j_add) if best_gain > 0 else None
                inside = np.flatnonzero(chosen)
                outside = np.flatnonzero(~chosen)
                if len(inside) and len(outside):
                    fits = (weights[outside][None, :]
                            - weights[inside][:, None] <= room)
                    gains = np.where(
                        fits,
                        values[outside][None, :]
                        - values[inside][:, None], -np.inf)
                    flat = int(np.argmax(gains))
                    if gains.flat[flat] > max(best_gain, 0.0):
                        ii, jj = np.unravel_index(flat, gains.shape)
                        best_gain = gains[ii, jj]
                        move = ("swap", int(inside[ii]),
                                int(outside[jj]))
                if move is None:
                    return chosen
                if move[0] == "add":
                    chosen[move[1]] = True
                else:
                    chosen[move[1]] = False
                    chosen[move[2]] = True

        best_x = np.zeros(n, dtype=bool)
        best_value = 0.0
        counter = [0]
        for gen in range(1, maxiter + 1):
            counter[0] += 1
            cand = local_search(construct())
            val = float(np.sum(values[cand]))
            if val > best_value:
                best_x, best_value = cand, val
        total_weight = float(np.sum(weights[best_x]))
        output = _output(maxiter, counter,
                         "GRASP: randomised greedy + add/swap "
                         "local search",
                         "همهٔ ساخت‌ها انجام شد",
                         extra={"totalWeight": total_weight})
        return H["multi_out"](it, [
            best_x.reshape(1, -1).astype(float),
            np.array([[best_value]]), np.array([[1.0]]), output])


    return {"grasp": (
        grasp,
        "[x, value, exitflag, output] = grasp(values, weights, capacity, opts)\n"
        "ساخت حریصانهٔ تصادفی GRASP برای کوله‌پشتی صفر و یک: فهرست نامزد محدود بر پایهٔ نسبت ارزش به وزن با پارامتر Alpha و جست‌وجوی محلی افزودن و تعویض یک‌به‌یک؛ گزینه‌ها MaxIter و Seed و Alpha اند و وزن کل در output.totalWeight است.\n"
        "مثال: [x, value] = grasp([60 100 120], [10 20 30], 50);",
        (-1, 4), "گراف و بهینه‌سازی")}
