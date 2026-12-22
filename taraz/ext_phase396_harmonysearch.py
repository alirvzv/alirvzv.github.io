"""Phase 396: harmonysearch -- improved harmony search.

[x, fval, exitflag, output] = harmonysearch(fun, nvars, lb, ub,
opts).  Harmony memory (PopSize harmonies); each improvisation
takes each variable from memory with probability HMCR (pitch
adjustment with probability PAR) or uniformly at random, and
replaces the worst harmony when better.  Improved HS: PAR
rises toward 0.9 and bandwidth decays 0.1 -> 1e-7 (unit cube).
opts: PopSize (30), MaxIter (8000 improvisations), Seed,
TolFun, HMCR (0.9), PAR (0.7).  x is a row."""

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



    def harmonysearch(it, a):
        name = "harmonysearch"
        n, lb, ub = _box(a, name)
        opts = _opts(a, 4, name,
                     ["PopSize", "MaxIter", "Seed", "TolFun",
                      "HMCR", "PAR"])
        pop = _int_opt(opts, "popsize", 30, 2, 10000, name, "PopSize")
        maxiter = _int_opt(opts, "maxiter", 8000, 1, 10000000, name,
                           "MaxIter")
        seed = _int_opt(opts, "seed", 0, 0, 2 ** 31 - 1, name, "Seed")
        tolfun = _float_opt(opts, "tolfun", 1e-12, 0.0, 1.0, name,
                            "TolFun", lo_open=True)
        hmcr = _float_opt(opts, "hmcr", 0.9, 0.0, 1.0, name, "HMCR")
        par0 = _float_opt(opts, "par", 0.7, 0.0, 1.0, name, "PAR")
        width = ub - lb
        counter = [0]
        f_real = _make_f(it, a[0], name, counter)

        def f(u):
            return f_real(lb + np.clip(u, 0.0, 1.0) * width)

        rng = np.random.default_rng(seed)
        # Harmony memory in unit-cube coordinates.
        HM = rng.random((pop, n))
        F = np.array([f(HM[i]) for i in range(pop)])
        flag = 0
        iters = 0
        for gen in range(1, maxiter + 1):
            iters = gen
            frac = gen / maxiter
            # Improved HS (Mahdavi): PAR rises toward 0.9 and the
            # pitch bandwidth decays exponentially 0.1 -> 1e-7, so
            # early improvisations explore and late ones refine.
            par = par0 + (0.9 - par0) * frac
            bw = 0.1 * (1e-6) ** frac
            cand = np.empty(n)
            for j in range(n):
                if rng.random() < hmcr:
                    cand[j] = HM[rng.integers(0, pop), j]
                    if rng.random() < par:
                        cand[j] += bw * (2 * rng.random() - 1)
                else:
                    cand[j] = rng.random()
            cand = np.clip(cand, 0.0, 1.0)
            fc = f(cand)
            worst = int(np.argmax(F))
            if fc < F[worst]:
                HM[worst], F[worst] = cand, fc
            if gen % 500 == 0 and np.max(F) - np.min(F) < tolfun:
                flag = 1
                break
        g = int(np.argmin(F))
        output = _output(iters, counter,
                         "improved harmony search (Mahdavi)",
                         "همگرایی TolFun" if flag
                         else "به MaxIter رسید")
        return _finish(it, lb + HM[g] * width, F[g], flag, output)


    return {"harmonysearch": (
        harmonysearch,
        "[x, fval, exitflag, output] = harmonysearch(fun, nvars, lb, ub, opts)\n"
        "جست‌وجوی هارمونی بهبودیافته: هر بداهه از حافظهٔ هارمونی با احتمال HMCR و تنظیم گام با احتمال PAR ساخته می‌شود و بدترین هارمونی را می‌گیرد؛ پهنای باند نمایی کاسته می‌شود. گزینه‌ها PopSize و MaxIter و Seed و TolFun و HMCR و PAR اند.\n"
        "مثال: [x, fval] = harmonysearch(@(x) sum(x.^2), 2, [-5 -5], [5 5], 'Seed', 1, 'MaxIter', 3000);",
        (-1, 4), "گراف و بهینه‌سازی")}
