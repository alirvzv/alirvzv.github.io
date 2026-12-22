"""Phase 281: fminimax -- minimize the maximum of a vector function.

[x, fval, maxfval, exitflag, output] = ...
    fminimax(fun, x0, A, b, Aeq, beq, lb, ub, nonlcon, opts)
solves min_x max_i F_i(x) subject to A x <= b, Aeq x = beq,
lb <= x <= ub and nonlcon(x) <= 0 (nonlcon returns c, or [c, ceq]
is not supported -- inequality only, stated in the help).  Method:
epigraph form min t s.t. F_i(x) - t <= 0, solved by SLSQP with
numerical Jacobians; the active set (indices attaining the max) is
reported in output.active.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def _empty(v):
        if isinstance(v, str):
            return False
        a = H["as_array"](v)
        return isinstance(a, np.ndarray) and a.size == 0

    def _matrix(v, what):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or np.iscomplexobj(a):
            raise EvalError(f"fminimax: {what} ماتریس حقیقی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"fminimax: {what} نباید NaN یا Inf داشته باشد")
        return a

    def fminimax(it, a):
        if len(a) < 2:
            raise EvalError(
                "fminimax دست‌کم دو ورودی می‌خواهد: "
                "[x, fval, maxfval] = fminimax(fun, x0)")
        fun = a[0]
        x0a = _matrix(a[1], "x0")
        if x0a.size == 0 or min(x0a.shape) != 1:
            raise EvalError("fminimax: x0 بردار ناتهی است")
        shape = x0a.shape
        x0 = x0a.ravel().copy()
        n = len(x0)
        args = list(a[2:]) + [None] * (8 - len(a))
        A = b = Aeq = beq = lb = ub = None
        if args[0] is not None and not _empty(args[0]):
            A = _matrix(args[0], "A")
            if A.shape[1] != n:
                raise EvalError(f"fminimax: A باید {n} ستون داشته باشد")
            if args[1] is None or _empty(args[1]):
                raise EvalError("fminimax: با A، بردار b هم لازم است")
            b = _matrix(args[1], "b").ravel()
            if len(b) != A.shape[0]:
                raise EvalError("fminimax: طول b با سطرهای A نمی‌خواند")
        if args[2] is not None and not _empty(args[2]):
            Aeq = _matrix(args[2], "Aeq")
            if Aeq.shape[1] != n:
                raise EvalError(f"fminimax: Aeq باید {n} ستون داشته باشد")
            if args[3] is None or _empty(args[3]):
                raise EvalError("fminimax: با Aeq، بردار beq هم لازم است")
            beq = _matrix(args[3], "beq").ravel()
            if len(beq) != Aeq.shape[0]:
                raise EvalError("fminimax: طول beq با سطرهای Aeq نمی‌خواند")
        for idx, name in ((4, "lb"), (5, "ub")):
            if args[idx] is not None and not _empty(args[idx]):
                v = _matrix(args[idx], name).ravel()
                if len(v) == 1:
                    v = np.full(n, v[0])
                if len(v) != n:
                    raise EvalError(f"fminimax: {name} باید {n} مؤلفه باشد")
                if name == "lb":
                    lb = v
                else:
                    ub = v
        if lb is not None and ub is not None and np.any(lb > ub):
            raise EvalError("fminimax: lb از ub بزرگ‌تر است")
        nonlcon = args[6] if len(args) > 6 else None
        if nonlcon is not None and _empty(nonlcon):
            nonlcon = None
        opts = {}
        if len(args) > 7 and args[7] is not None:
            if isinstance(args[7], StructArray) and args[7].size == 1:
                opts = {k.lower(): v
                        for k, v in args[7].data[0][0].items()}
            else:
                raise EvalError("fminimax: opts ساختار است")
        unknown = set(opts) - {"maxiter", "tolfun"}
        if unknown:
            raise EvalError(
                "fminimax: گزینهٔ ناشناخته: "
                + "، ".join(sorted(unknown))
                + "؛ گزینه‌ها MaxIter و TolFun اند")
        maxiter = 1000
        if "maxiter" in opts:
            mf = float(H["scalar"](opts["maxiter"]))
            if mf != int(mf) or mf < 1:
                raise EvalError("fminimax: MaxIter عدد صحیح مثبت است")
            maxiter = int(mf)
        tolfun = float(H["scalar"](opts["tolfun"])) \
            if "tolfun" in opts else 1e-12
        if tolfun <= 0:
            raise EvalError("fminimax: TolFun مثبت است")

        counter = [0]

        def call(fnc, v, what):
            counter[0] += 1
            if counter[0] > 200000:
                raise EvalError("fminimax: شمار ارزیابی تابع از حد گذشت")
            arg = v.reshape(shape)
            if isinstance(fnc, str):
                out = it.call_named(fnc, [arg], 1)
            else:
                try:
                    out = it.call_handle(fnc, [arg], 1)
                except AttributeError:
                    raise EvalError(
                        f"fminimax: {what} دستگیرهٔ تابع (@f) است"
                    ) from None
            arr = H["as_array"](out)
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                    or arr.size == 0:
                raise EvalError(
                    f"fminimax: {what} باید بردار حقیقی ناتهی برگرداند")
            vals = np.asarray(arr, dtype=float).ravel()
            if not np.all(np.isfinite(vals)):
                raise EvalError(f"fminimax: {what} در نقطه‌ای متناهی نیست")
            return vals

        F0 = call(fun, x0, "fun")
        m = len(F0)
        c0 = call(nonlcon, x0, "nonlcon") if nonlcon is not None \
            else np.zeros(0)

        from scipy.optimize import minimize, LinearConstraint, Bounds
        # Epigraph variables z = [x; t].
        def obj(z):
            return z[-1]

        def obj_jac(z):
            g = np.zeros(n + 1)
            g[-1] = 1.0
            return g

        def epi(z):
            return z[-1] - call(fun, z[:n], "fun")

        def epi_jac(z):
            J = np.zeros((m, n + 1))
            for j in range(n):
                h = 1e-6 * max(1.0, abs(z[j]))
                zp = z.copy(); zp[j] += h
                zm = z.copy(); zm[j] -= h
                J[:, j] = -(call(fun, zp[:n], "fun")
                            - call(fun, zm[:n], "fun")) / (2 * h)
            J[:, -1] = 1.0
            return J

        cons = [{"type": "ineq", "fun": epi, "jac": epi_jac}]
        if A is not None:
            cons.append(LinearConstraint(
                np.hstack([A, np.zeros((A.shape[0], 1))]),
                -np.inf, b))
        if Aeq is not None:
            cons.append(LinearConstraint(
                np.hstack([Aeq, np.zeros((Aeq.shape[0], 1))]),
                beq, beq))
        if nonlcon is not None:
            cons.append({"type": "ineq",
                         "fun": lambda z: -call(nonlcon, z[:n],
                                                 "nonlcon")})
        lo = np.concatenate([lb if lb is not None
                             else np.full(n, -np.inf), [-np.inf]])
        hi = np.concatenate([ub if ub is not None
                             else np.full(n, np.inf), [np.inf]])
        z0 = np.concatenate([np.clip(x0, lo[:n], hi[:n]),
                             [np.max(F0)]])
        sol = minimize(obj, z0, jac=obj_jac, method="SLSQP",
                       bounds=Bounds(lo, hi), constraints=cons,
                       options={"maxiter": maxiter, "ftol": tolfun})
        x = sol.x[:n]
        fval = call(fun, x, "fun")
        maxfval = float(np.max(fval))
        # Feasibility audit: never report success on a violated point.
        viol = 0.0
        if A is not None:
            viol = max(viol, float(np.max(A @ x - b)))
        if Aeq is not None:
            viol = max(viol, float(np.max(np.abs(Aeq @ x - beq))))
        if lb is not None:
            viol = max(viol, float(np.max(lb - x)))
        if ub is not None:
            viol = max(viol, float(np.max(x - ub)))
        if nonlcon is not None:
            viol = max(viol, float(np.max(call(nonlcon, x,
                                                "nonlcon"))))
        exitflag = 1 if sol.success and viol <= 1e-7 else \
            (0 if viol <= 1e-7 else -2)
        active = np.where(fval >= maxfval
                          - 1e-7 * max(1.0, abs(maxfval)))[0] + 1
        fields = ["iterations", "funcCount", "algorithm", "active",
                  "message"]
        msgs = {1: "همگرا شد", 0: "به MaxIter رسید یا توقف زودهنگام",
                -2: "نقطهٔ شدنی یافت نشد؛ قیدها ناسازگارند"}
        row = {"iterations": np.array([[float(sol.nit)]]),
               "funcCount": np.array([[float(counter[0])]]),
               "algorithm": "epigraph-SLSQP",
               "active": active.astype(float).reshape(1, -1),
               "message": msgs[exitflag]}
        output = StructArray(fields, [[row]])
        return H["multi_out"](it, [
            x.reshape(shape), fval.reshape(-1, 1),
            np.array([[maxfval]]), np.array([[float(exitflag)]]),
            output])

    return {"fminimax": (
        fminimax,
        "[x, fval, maxfval, exitflag, output] = fminimax(fun, x0, "
        "A, b, Aeq, beq, lb, ub, nonlcon, opts)\n"
        "کمینه‌سازی بیشینه: min_x max_i F_i(x) با قیدهای خطی A*x<=b و "
        "Aeq*x=beq و کران lb/ub و قید غیرخطی nonlcon(x)<=0 (جای خالی "
        "[] یعنی بدون آن قید)؛ روش فرم اپی‌گراف و SLSQP است و "
        "output.active اندیس‌های فعالِ بیشینه در جواب را می‌دهد.\n"
        "مثال: [x, fval, mx] = fminimax("
        "@(x) [(x(1)-1)^2; (x(1)+1)^2], 0);",
        (-1, 5), "گراف و بهینه‌سازی")}
