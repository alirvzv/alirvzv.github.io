"""Phase 386: differentialevolution -- global DE (scipy).

[x, fval, exitflag, output] = differentialevolution(fun, nvars,
lb, ub, opts).  Storn-Price differential evolution via
scipy.optimize.differential_evolution (DE/rand/1/bin, Latin-
hypercube init, dithered mutation unless Mutation is fixed,
L-BFGS-B polish).  opts: PopSize (total population, default
15*nvars), MaxIter (generations, 300), Seed, TolFun, Mutation
(0,2], Crossover [0,1].  x is a row; fun receives a column."""
import math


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


    def differentialevolution(it, a):
        name = "differentialevolution"
        n, lb, ub = _box(a, name)
        opts = _opts(a, 4, name,
                     ["PopSize", "MaxIter", "Seed", "TolFun",
                      "Mutation", "Crossover"])
        pop = _int_opt(opts, "popsize", 15 * n, 4, 10000, name,
                       "PopSize")
        maxiter = _int_opt(opts, "maxiter", 300, 1, 100000, name,
                           "MaxIter")
        seed = _int_opt(opts, "seed", 0, 0, 2 ** 31 - 1, name, "Seed")
        tolfun = _float_opt(opts, "tolfun", 1e-10, 0.0, 1.0, name,
                            "TolFun", lo_open=True)
        # Default mutation dithers in [0.5, 1] (scipy); a scalar
        # Mutation option fixes the factor.
        mut = _float_opt(opts, "mutation", -1.0, 0.0, 2.0, name,
                         "Mutation", lo_open=True)             if "mutation" in opts else (0.5, 1.0)
        cross = _float_opt(opts, "crossover", 0.7, 0.0, 1.0, name,
                           "Crossover")
        counter = [0]
        f = _make_f(it, a[0], name, counter)
        from scipy.optimize import differential_evolution as _de
        # scipy popsize is a multiplier of n; translate total PopSize.
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            res = _de(f, list(zip(lb, ub)), maxiter=maxiter,
                      popsize=max(1, int(round(pop / n))),
                      tol=tolfun, mutation=mut, recombination=cross,
                      seed=seed, polish=True,
                      init="latinhypercube", updating="deferred")
        flag = 1 if res.success else 0
        output = _output(
            res.nit, counter,
            "DE/rand/1/bin + L-BFGS-B polish (scipy)",
            "همگرایی TolFun" if flag else "به MaxIter رسید")
        return _finish(it, res.x, res.fun, flag, output)


    return {"differentialevolution": (
        differentialevolution,
        "[x, fval, exitflag, output] = differentialevolution(fun, nvars, lb, ub, opts)\n"
        "تکامل تفاضلی سراسری روی جعبهٔ [lb, ub] (DE/rand/1/bin با آغاز لاتین-هایپرکیوب و پرداخت L-BFGS-B)؛ گزینه‌ها PopSize (جمعیت کل) و MaxIter و Seed و TolFun و Mutation و Crossover اند و Seed یکسان اجرا را دقیقاً تکرار می‌کند.\n"
        "مثال: [x, fval] = differentialevolution(@(x) sum(x.^2), 2, [-5 -5], [5 5], 'Seed', 1);",
        (-1, 4), "گراف و بهینه‌سازی")}
