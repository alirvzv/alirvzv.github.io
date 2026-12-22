"""Phase 390: cmaes -- CMA-ES from scratch (Hansen).

[x, fval, exitflag, output] = cmaes(fun, nvars, lb, ub, opts).
(mu,lambda)-CMA-ES with cumulative step-size adaptation,
rank-one + rank-mu covariance update, eigendecomposition each
generation; box by clipping.  opts: PopSize (lambda, default
4+floor(3 ln n)), MaxIter (300*n), Seed, TolFun, Sigma (initial
step, default 0.3 mean width), X0 (default box centre).
x is a row; fun receives a column."""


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


    def cmaes(it, a):
        name = "cmaes"
        n, lb, ub = _box(a, name)
        opts = _opts(a, 4, name,
                     ["PopSize", "MaxIter", "Seed", "TolFun",
                      "Sigma", "X0"])
        width = ub - lb
        lam = _int_opt(opts, "popsize",
                       4 + int(3 * np.log(max(n, 2))), 4, 10000,
                       name, "PopSize")
        maxiter = _int_opt(opts, "maxiter", 300 * n, 1, 1000000,
                           name, "MaxIter")
        seed = _int_opt(opts, "seed", 0, 0, 2 ** 31 - 1, name, "Seed")
        tolfun = _float_opt(opts, "tolfun", 1e-12, 0.0, 1.0, name,
                            "TolFun", lo_open=True)
        sigma = _float_opt(opts, "sigma", 0.3 * float(np.mean(width)),
                           0.0, 1e12, name, "Sigma", lo_open=True)
        rng = np.random.default_rng(seed)
        if "x0" in opts:
            arr = H["as_array"](opts["x0"])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
                raise EvalError("cmaes: X0 بردار حقیقی است")
            mean = np.asarray(arr, dtype=float).ravel()
            if len(mean) != n or np.any(mean < lb) or np.any(mean > ub):
                raise EvalError(
                    "cmaes: X0 درون جعبه و با nvars مؤلفه است")
        else:
            mean = 0.5 * (lb + ub)
        counter = [0]
        f = _make_f(it, a[0], name, counter)

        # Hansen (mu, lambda)-CMA-ES with CSA step-size control and
        # rank-one + rank-mu covariance update.  Box handled by
        # clipping evaluated points; the update uses clipped steps.
        mu = lam // 2
        w_raw = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        weights = w_raw / np.sum(w_raw)
        mueff = 1.0 / np.sum(weights ** 2)
        cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        cs = (mueff + 2) / (n + mueff + 5)
        c1 = 2 / ((n + 1.3) ** 2 + mueff)
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff)
                  / ((n + 2) ** 2 + mueff))
        damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
        pc = np.zeros(n)
        ps = np.zeros(n)
        B = np.eye(n)
        D = np.ones(n)
        C = np.eye(n)
        invsqrtC = np.eye(n)
        chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        xbest = mean.copy()
        fbest = f(mean)
        flag = 0
        iters = 0
        stall = 0
        for gen in range(1, maxiter + 1):
            iters = gen
            Z = rng.standard_normal((lam, n))
            Y = (Z * D) @ B.T
            X = np.clip(mean + sigma * Y, lb, ub)
            F = np.array([f(X[i]) for i in range(lam)])
            order = np.argsort(F)
            if F[order[0]] < fbest:
                xbest, fbest = X[order[0]].copy(), float(F[order[0]])
            sel = order[:mu]
            y_w = np.sum(weights[:, None]
                         * (X[sel] - mean) / sigma, axis=0)
            mean = np.clip(mean + sigma * y_w, lb, ub)
            # Evolution paths.
            ps = ((1 - cs) * ps
                  + np.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ y_w))
            hsig = float(np.linalg.norm(ps)
                         / np.sqrt(1 - (1 - cs) ** (2 * gen))
                         < 1.4 + 2 / (n + 1))
            pc = ((1 - cc) * pc
                  + hsig * np.sqrt(cc * (2 - cc) * mueff) * y_w)
            # Covariance: rank-one + rank-mu on clipped steps.
            steps = (X[sel] - (mean - sigma * y_w)) / sigma
            C = ((1 - c1 - cmu) * C
                 + c1 * (np.outer(pc, pc)
                         + (1 - hsig) * cc * (2 - cc) * C)
                 + cmu * (steps.T @ (weights[:, None] * steps)))
            C = 0.5 * (C + C.T)
            sigma *= float(np.exp((cs / damps)
                                  * (np.linalg.norm(ps) / chi_n - 1)))
            sigma = min(max(sigma, 1e-14), 1e6 * float(np.max(width)))
            # Eigendecomposition (C symmetric PSD up to rounding).
            evals, B = np.linalg.eigh(C)
            evals = np.maximum(evals, 1e-20)
            D = np.sqrt(evals)
            invsqrtC = (B / D) @ B.T
            if np.max(F) - np.min(F) < tolfun and gen > 10:
                stall += 1
                if stall >= 10:
                    flag = 1
                    break
            else:
                stall = 0
            if sigma * float(np.max(D)) < 1e-13 * float(np.max(width)):
                flag = 1
                break
        output = _output(iters, counter,
                         "(mu,lambda)-CMA-ES, CSA + rank-mu",
                         "همگرایی TolFun/گام" if flag
                         else "به MaxIter رسید")
        return _finish(it, xbest, fbest, flag, output)


    return {"cmaes": (
        cmaes,
        "[x, fval, exitflag, output] = cmaes(fun, nvars, lb, ub, opts)\n"
        "راهبرد تکامل سازگار با ماتریس کوواریانس (CMA-ES): سازگاری گام CSA و به‌روزرسانی کوواریانس رتبه‌یک و رتبه-mu؛ گزینه‌ها PopSize و MaxIter و Seed و TolFun و Sigma و X0 اند و برای مسائل بدشرط و دره‌های باریک ساخته شده است.\n"
        "مثال: [x, fval] = cmaes(@(x) sum(x.^2), 2, [-5 -5], [5 5], 'Seed', 1);",
        (-1, 4), "گراف و بهینه‌سازی")}
