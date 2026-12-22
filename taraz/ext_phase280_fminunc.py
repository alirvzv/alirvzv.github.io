"""Phase 280: fminunc -- unconstrained minimization by BFGS.

[x, fval, exitflag, output, grad, hessinv] = fminunc(fun, x0, opts)
Quasi-Newton BFGS with a backtracking Armijo line search and
central-difference gradients; the inverse-Hessian approximation is
returned as hessinv.  Options (struct or name-value): MaxIter,
TolFun, TolX.  exitflag 1 = first-order optimality reached,
0 = MaxIter reached.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def fminunc(it, a):
        if len(a) < 2:
            raise EvalError(
                "fminunc دست‌کم دو ورودی می‌خواهد: "
                "[x, fval] = fminunc(@(x) sum(x.^2), [1; 1])")
        fun = a[0]
        x0a = H["as_array"](a[1])
        if not isinstance(x0a, np.ndarray) or np.iscomplexobj(x0a) \
                or x0a.size == 0 or min(x0a.shape) != 1:
            raise EvalError("fminunc: x0 بردار حقیقی ناتهی است")
        shape = x0a.shape
        x = np.asarray(x0a, dtype=float).ravel().copy()
        if not np.all(np.isfinite(x)):
            raise EvalError("fminunc: x0 نباید NaN یا Inf داشته باشد")
        n = len(x)

        opts = {}
        rest = a[2:]
        if rest and isinstance(rest[0], StructArray):
            if len(rest) != 1 or rest[0].size != 1:
                raise EvalError("fminunc: opts یک ساختار است")
            opts = {k.lower(): v
                    for k, v in rest[0].data[0][0].items()}
        elif rest:
            raw = H["name_value"]("fminunc", rest,
                                  ["MaxIter", "TolFun", "TolX"])
            opts = {k.lower(): v for k, v in raw.items()}
        unknown = set(opts) - {"maxiter", "tolfun", "tolx"}
        if unknown:
            raise EvalError(
                "fminunc: گزینهٔ ناشناخته: "
                + "، ".join(sorted(unknown))
                + "؛ گزینه‌ها MaxIter و TolFun و TolX اند")
        maxiter = 400 * n
        if "maxiter" in opts:
            mf = float(H["scalar"](opts["maxiter"]))
            if mf != int(mf) or mf < 1:
                raise EvalError("fminunc: MaxIter عدد صحیح مثبت است")
            maxiter = int(mf)
        tolfun = float(H["scalar"](opts["tolfun"])) \
            if "tolfun" in opts else 1e-10
        tolx = float(H["scalar"](opts["tolx"])) \
            if "tolx" in opts else 1e-10
        if tolfun <= 0 or tolx <= 0:
            raise EvalError("fminunc: TolFun و TolX مثبت‌اند")

        counter = [0]

        def f(v):
            counter[0] += 1
            if counter[0] > 200000:
                raise EvalError("fminunc: شمار ارزیابی تابع از حد گذشت")
            arg = v.reshape(shape)
            if isinstance(fun, str):
                out = it.call_named(fun, [arg], 1)
            else:
                try:
                    out = it.call_handle(fun, [arg], 1)
                except AttributeError:
                    raise EvalError(
                        "fminunc: تابع دستگیرهٔ تابع (@f) یا نام تابع است"
                    ) from None
            arr = H["as_array"](out)
            if not isinstance(arr, np.ndarray) or arr.size != 1 \
                    or np.iscomplexobj(arr):
                raise EvalError("fminunc: تابع باید اسکالر حقیقی برگرداند")
            val = float(np.asarray(arr, dtype=float).ravel()[0])
            if not math.isfinite(val):
                raise EvalError(
                    "fminunc: تابع در نقطه‌ای متناهی نیست؛ x0 را عوض کن")
            return val

        def grad(v, fv):
            g = np.zeros(n)
            for j in range(n):
                h = 1e-6 * max(1.0, abs(v[j]))
                vp = v.copy(); vp[j] += h
                vm = v.copy(); vm[j] -= h
                g[j] = (f(vp) - f(vm)) / (2 * h)
            return g

        fx = f(x)
        g = grad(x, fx)
        Hinv = np.eye(n)
        exitflag = 0
        iters = 0
        for k in range(1, maxiter + 1):
            iters = k
            if np.linalg.norm(g, np.inf) <= max(tolfun, tolx):
                exitflag = 1
                iters = k - 1
                break
            p = -Hinv @ g
            if np.dot(p, g) >= 0:  # lost positive definiteness
                Hinv = np.eye(n)
                p = -g
            # Backtracking Armijo.
            slope = np.dot(g, p)
            step = 1.0
            accepted = False
            for _ in range(60):
                xn = x + step * p
                fn = f(xn)
                if fn <= fx + 1e-4 * step * slope:
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                exitflag = -2
                break
            gn = grad(xn, fn)
            s = xn - x
            yv = gn - g
            ys = np.dot(yv, s)
            if ys > 1e-14 * np.linalg.norm(s) * np.linalg.norm(yv):
                rho = 1.0 / ys
                I = np.eye(n)
                Hinv = (I - rho * np.outer(s, yv)) @ Hinv \
                    @ (I - rho * np.outer(yv, s)) \
                    + rho * np.outer(s, s)
            if abs(fx - fn) <= tolfun * max(1.0, abs(fx)) \
                    and np.linalg.norm(s, np.inf) <= tolx:
                x, fx, g = xn, fn, gn
                exitflag = 1
                break
            x, fx, g = xn, fn, gn
        else:
            iters = maxiter
        if exitflag == 0 and np.linalg.norm(g, np.inf) \
                <= max(tolfun, tolx):
            exitflag = 1
        fields = ["iterations", "funcCount", "algorithm",
                  "firstorderopt", "message"]
        msgs = {1: "همگرا شد: بهینگی مرتبهٔ نخست برقرار است",
                0: "به MaxIter رسید",
                -2: "جست‌وجوی خطی پیشرفتی نیافت"}
        row = {"iterations": np.array([[float(iters)]]),
               "funcCount": np.array([[float(counter[0])]]),
               "algorithm": "BFGS",
               "firstorderopt": np.array(
                   [[float(np.linalg.norm(g, np.inf))]]),
               "message": msgs.get(exitflag, "")}
        output = StructArray(fields, [[row]])
        return H["multi_out"](it, [
            x.reshape(shape), np.array([[fx]]),
            np.array([[float(exitflag)]]), output,
            g.reshape(shape), Hinv])

    return {"fminunc": (
        fminunc,
        "[x, fval, exitflag, output, grad, hessinv] = "
        "fminunc(fun, x0, opts)\n"
        "کمینه‌سازی نامقید شبه‌نیوتن BFGS با جست‌وجوی خطی آرمیجو و "
        "گرادیان تفاضل مرکزی؛ hessinv تقریب وارون هسین در جواب است. "
        "گزینه‌ها (ساختار یا نام-مقدار): MaxIter و TolFun و TolX. "
        "exitflag یک یعنی بهینگی مرتبهٔ نخست و صفر یعنی MaxIter.\n"
        "مثال: [x, fval] = fminunc(@(x) (x(1)-1)^2 + (x(2)-2)^2, "
        "[0; 0]);",
        (-1, 6), "گراف و بهینه‌سازی")}
