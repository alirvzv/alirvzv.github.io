"""Phase 389: shgo -- simplicial homology global optimisation.

[x, fval, exitflag, output] = shgo(fun, nvars, lb, ub, opts)
via scipy.optimize.shgo: deterministic sampling (Sobol by
default), simplicial homology of sublevel sets, local
minimisation from each homology class.  No Seed -- the run is
deterministic.  opts: MaxIter (homology iterations, 3),
SamplingMethod ('sobol'|'simplicial'|'halton'), TolFun.
output.nLocalMinima counts the local minima found.  x is a row."""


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


    def shgo(it, a):
        name = "shgo"
        n, lb, ub = _box(a, name)
        opts = _opts(a, 4, name,
                     ["MaxIter", "SamplingMethod", "TolFun"])
        maxiter = _int_opt(opts, "maxiter", 3, 1, 1000, name,
                           "MaxIter")
        tolfun = _float_opt(opts, "tolfun", 1e-12, 0.0, 1.0, name,
                            "TolFun", lo_open=True)
        method = "sobol"
        if "samplingmethod" in opts:
            method = H["text_of"](opts["samplingmethod"])
            if method is None or method.lower() not in (
                    "sobol", "simplicial", "halton"):
                raise EvalError(
                    "shgo: SamplingMethod یکی از 'sobol' و "
                    "'simplicial' و 'halton' است")
            method = method.lower()
        counter = [0]
        f = _make_f(it, a[0], name, counter)
        from scipy.optimize import shgo as _shgo
        res = _shgo(f, list(zip(lb, ub)),
                    options={"maxiter": maxiter, "f_tol": tolfun},
                    sampling_method=method)
        flag = 1 if res.success else 0
        n_local = 0
        if getattr(res, "xl", None) is not None:
            n_local = int(np.atleast_2d(res.xl).shape[0])
        output = _output(
            getattr(res, "nit", maxiter), counter,
            "simplicial homology global optimisation (scipy shgo)",
            "همگرایی" if flag else "به MaxIter رسید",
            extra={"nLocalMinima": n_local})
        return _finish(it, res.x, res.fun, flag, output)


    return {"shgo": (
        shgo,
        "[x, fval, exitflag, output] = shgo(fun, nvars, lb, ub, opts)\n"
        "بهینه‌سازی سراسری همولوژی سادگی (SHGO): نمونه‌برداری قطعی، همولوژی زیرترازها و کمینه‌سازی محلی از هر کلاس؛ گزینه‌ها MaxIter و SamplingMethod و TolFun اند و شمار کمینه‌های محلی در output.nLocalMinima است.\n"
        "مثال: [x, fval] = shgo(@(x) sum(x.^2), 2, [-5 -5], [5 5]);",
        (-1, 4), "گراف و بهینه‌سازی")}
