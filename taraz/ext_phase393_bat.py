"""Phase 393: bat -- Yang bat algorithm (echolocation).

[x, fval, exitflag, output] = bat(fun, nvars, lb, ub, opts).
Frequency-tuned velocity toward the best bat, local random walk
around the best gated by pulse rate, acceptance gated by
loudness; loudness decays x0.9 and pulse rate rises toward
PulseRate on each accepted improvement.  Unit-cube coordinates.
opts: PopSize (25), MaxIter (400), Seed, TolFun, Fmax (2),
Loudness (0.9), PulseRate (0.5).  x is a row."""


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


    def bat(it, a):
        name = "bat"
        n, lb, ub = _box(a, name)
        opts = _opts(a, 4, name,
                     ["PopSize", "MaxIter", "Seed", "TolFun",
                      "Fmax", "Loudness", "PulseRate"])
        pop = _int_opt(opts, "popsize", 25, 4, 10000, name,
                       "PopSize")
        maxiter = _int_opt(opts, "maxiter", 400, 1, 1000000,
                           name, "MaxIter")
        seed = _int_opt(opts, "seed", 0, 0, 2 ** 31 - 1, name, "Seed")
        tolfun = _float_opt(opts, "tolfun", 1e-10, 0.0, 1.0, name,
                            "TolFun", lo_open=True)
        fmax = _float_opt(opts, "fmax", 2.0, 0.0, 1e6, name,
                          "Fmax", lo_open=True)
        a0 = _float_opt(opts, "loudness", 0.9, 0.0, 10.0, name,
                        "Loudness", lo_open=True)
        r0 = _float_opt(opts, "pulserate", 0.5, 0.0, 1.0, name,
                        "PulseRate")
        width = ub - lb
        counter = [0]
        f_real = _make_f(it, a[0], name, counter)

        def f(u):
            return f_real(lb + np.clip(u, 0.0, 1.0) * width)

        rng = np.random.default_rng(seed)
        U = rng.random((pop, n))
        F = np.array([f(U[i]) for i in range(pop)])
        g = int(np.argmin(F))
        ubest, fbest = U[g].copy(), float(F[g])
        flag = 0
        iters = 0
        stall = 0
        V = np.zeros((pop, n))
        loud = np.full(pop, a0)
        rate = np.zeros(pop)
        for gen in range(1, maxiter + 1):
            iters = gen
            freq = fmax * rng.random(pop)
            V = np.clip(V + (U - ubest) * freq[:, None], -1.0, 1.0)
            cand = np.clip(U + V, 0.0, 1.0)
            # Local search around the best bat when the pulse rate
            # is not exceeded; walk scale follows mean loudness,
            # which decays as bats accept improvements.
            local = rng.random(pop) > rate
            if np.any(local):
                walk = 0.05 * float(np.mean(loud))
                cand[local] = np.clip(
                    ubest + walk * rng.standard_normal(
                        (int(np.sum(local)), n)), 0.0, 1.0)
            Fc = np.array([f(cand[i]) for i in range(pop)])
            accept = (rng.random(pop) < loud) & (Fc < F)
            U[accept] = cand[accept]
            F[accept] = Fc[accept]
            loud[accept] *= 0.9
            rate[accept] = r0 * (1 - np.exp(-0.9 * gen))
            g = int(np.argmin(F))
            if F[g] < fbest:
                ubest, fbest = U[g].copy(), float(F[g])
            if np.max(F) - np.min(F) < tolfun:
                stall += 1
                if stall >= 20:
                    flag = 1
                    break
            else:
                stall = 0
        output = _output(iters, counter,
                         "bat algorithm (Yang), echolocation",
                         "همگرایی TolFun" if flag
                         else "به MaxIter رسید")
        return _finish(it, lb + ubest * width, fbest, flag, output)


    return {"bat": (
        bat,
        "[x, fval, exitflag, output] = bat(fun, nvars, lb, ub, opts)\n"
        "الگوریتم خفاش یانگ (پژواک‌یابی): سرعت تنظیم‌شده با بسامد به سوی بهترین خفاش، گام محلی پیرامون بهترین با نرخ پالس و پذیرش با بلندی صدای کاهنده؛ گزینه‌ها PopSize و MaxIter و Seed و TolFun و Fmax و Loudness و PulseRate اند.\n"
        "مثال: [x, fval] = bat(@(x) sum(x.^2), 2, [-5 -5], [5 5], 'Seed', 1);",
        (-1, 4), "گراف و بهینه‌سازی")}
