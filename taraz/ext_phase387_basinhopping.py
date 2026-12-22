"""Phase 387: basinhopping -- basin-hopping global search (scipy).

[x, fval, exitflag, output] = basinhopping(fun, nvars, lb, ub,
opts).  Random displacement + bounded L-BFGS-B local minimisation
+ Metropolis acceptance at Temperature, via scipy.  opts:
MaxIter (hops, 50), Seed, StepSize (default a quarter of the
mean box width), Temperature (1), X0.  x is a row."""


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


    def basinhopping(it, a):
        name = "basinhopping"
        n, lb, ub = _box(a, name)
        opts = _opts(a, 4, name,
                     ["MaxIter", "Seed", "StepSize", "Temperature",
                      "X0"])
        maxiter = _int_opt(opts, "maxiter", 50, 1, 100000, name,
                           "MaxIter")
        seed = _int_opt(opts, "seed", 0, 0, 2 ** 31 - 1, name, "Seed")
        width = ub - lb
        step = _float_opt(opts, "stepsize", 0.25 * float(np.mean(width)),
                          0.0, 1e12, name, "StepSize", lo_open=True)
        temp = _float_opt(opts, "temperature", 1.0, 0.0, 1e12, name,
                          "Temperature", lo_open=True)
        rng = np.random.default_rng(seed)
        if "x0" in opts:
            arr = H["as_array"](opts["x0"])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
                raise EvalError("basinhopping: X0 بردار حقیقی است")
            x0 = np.asarray(arr, dtype=float).ravel()
            if len(x0) != n or np.any(x0 < lb) or np.any(x0 > ub):
                raise EvalError(
                    "basinhopping: X0 درون جعبه و با nvars مؤلفه است")
        else:
            x0 = lb + width * rng.random(n)
        counter = [0]
        f = _make_f(it, a[0], name, counter)
        from scipy.optimize import basinhopping as _bh

        def take_step(x):
            return np.clip(x + rng.uniform(-step, step, size=n),
                           lb, ub)

        res = _bh(f, x0, niter=maxiter, T=temp, take_step=take_step,
                  seed=seed,
                  minimizer_kwargs={"method": "L-BFGS-B",
                                    "bounds": list(zip(lb, ub))})
        output = _output(res.nit, counter,
                         "basin-hopping + L-BFGS-B (scipy)",
                         "همهٔ پرش‌ها انجام شد")
        return _finish(it, np.clip(res.x, lb, ub), res.fun, 1, output)


    return {"basinhopping": (
        basinhopping,
        "[x, fval, exitflag, output] = basinhopping(fun, nvars, lb, ub, opts)\n"
        "پرش حوضه: جابه‌جایی تصادفی، کمینه‌سازی محلی L-BFGS-B در جعبه و پذیرش متروپولیس با دمای Temperature؛ گزینه‌ها MaxIter (شمار پرش) و Seed و StepSize و Temperature و X0 اند.\n"
        "مثال: [x, fval] = basinhopping(@(x) sum(x.^2), 2, [-5 -5], [5 5], 'Seed', 1, 'MaxIter', 20);",
        (-1, 4), "گراف و بهینه‌سازی")}
