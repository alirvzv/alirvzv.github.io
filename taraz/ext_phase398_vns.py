"""Phase 398: vns -- variable neighbourhood search (Mladenovic).

[x, fval, exitflag, output] = vns(fun, nvars, lb, ub, opts).
Shake in neighbourhood k (Gaussian radius 0.02*2.5^(k-1) in
unit-cube coordinates), descend by Powell direction-set search;
improvement resets k to 1, failure advances k.  Stops after
two full dry cycles (exitflag 1) or MaxIter shakes.
opts: MaxIter (60 shakes), Seed, TolFun, X0, Neighborhoods
(5).  x is a row; fun receives a column."""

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



    def vns(it, a):
        name = "vns"
        n, lb, ub = _box(a, name)
        opts = _opts(a, 4, name,
                     ["MaxIter", "Seed", "TolFun", "X0",
                      "Neighborhoods"])
        maxiter = _int_opt(opts, "maxiter", 60, 1, 1000000, name,
                           "MaxIter")
        seed = _int_opt(opts, "seed", 0, 0, 2 ** 31 - 1, name, "Seed")
        tolfun = _float_opt(opts, "tolfun", 1e-12, 0.0, 1.0, name,
                            "TolFun", lo_open=True)
        kmax = _int_opt(opts, "neighborhoods", 5, 1, 50, name,
                        "Neighborhoods")
        width = ub - lb
        counter = [0]
        f_real = _make_f(it, a[0], name, counter)

        def f(u):
            return f_real(lb + np.clip(u, 0.0, 1.0) * width)

        rng = np.random.default_rng(seed)
        if "x0" in opts:
            arr = H["as_array"](opts["x0"])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
                raise EvalError("vns: X0 بردار حقیقی است")
            x0 = np.asarray(arr, dtype=float).ravel()
            if len(x0) != n or np.any(x0 < lb) or np.any(x0 > ub):
                raise EvalError("vns: X0 درون جعبه و با nvars مؤلفه است")
            u0 = (x0 - lb) / width
        else:
            u0 = rng.random(n)

        def local_search(u, fu, step0):
            # Powell direction-set descent in the unit cube (the
            # VND local-search operator); step0 is unused now that
            # Powell sets its own line searches, kept for the
            # shaking-radius interface.
            from scipy.optimize import minimize as _minimize
            res = _minimize(f, np.clip(u, 0.0, 1.0), method="Powell",
                            bounds=[(0.0, 1.0)] * n,
                            options={"xtol": 1e-9, "ftol": 1e-12,
                                     "maxiter": 10000})
            cand = np.clip(res.x, 0.0, 1.0)
            fc = f(cand)
            return (cand, fc) if fc < fu else (u, fu)

        ubest, fbest = local_search(u0, f(u0), 0.25)
        # Shaking radii grow geometrically across neighbourhoods.
        radii = 0.02 * (2.5 ** np.arange(kmax))
        flag = 0
        iters = 0
        k = 0
        dry_cycles = 0
        for gen in range(1, maxiter + 1):
            iters = gen
            shaken = np.clip(
                ubest + radii[k] * rng.standard_normal(n), 0.0, 1.0)
            cand, fc = local_search(shaken, f(shaken),
                                    max(0.05, radii[k]))
            if fc < fbest - tolfun:
                ubest, fbest = cand, fc
                k = 0
                dry_cycles = 0
            else:
                k += 1
                if k >= kmax:
                    k = 0
                    dry_cycles += 1
                    if dry_cycles >= 2:
                        flag = 1
                        break
        output = _output(iters, counter,
                         "variable neighbourhood search, "
                         "Powell local search",
                         "دو چرخهٔ همسایگی بی‌بهبود" if flag
                         else "به MaxIter رسید")
        return _finish(it, lb + ubest * width, fbest, flag, output)


    return {"vns": (
        vns,
        "[x, fval, exitflag, output] = vns(fun, nvars, lb, ub, opts)\n"
        "جست‌وجوی همسایگی متغیر: تکان در همسایگی k با شعاع فزاینده و فرود با جست‌وجوی پاول؛ بهبود k را به یک برمی‌گرداند و شکست آن را پیش می‌برد. گزینه‌ها MaxIter و Seed و TolFun و X0 و Neighborhoods اند.\n"
        "مثال: [x, fval] = vns(@(x) sum(x.^2), 2, [-5 -5], [5 5], 'Seed', 1);",
        (-1, 4), "گراف و بهینه‌سازی")}
