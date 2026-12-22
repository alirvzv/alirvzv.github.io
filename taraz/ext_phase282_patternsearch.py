"""Phase 282: patternsearch -- direct search (generalized pattern).

[x, fval, exitflag, output] = patternsearch(fun, x0, A, b, Aeq, beq,
lb, ub, opts) minimizes a possibly nonsmooth fun without derivatives:
poll coordinate and pairwise-diagonal directions around
the incumbent (complete polling), expand
the mesh x2 on success, contract x0.5 on failure, stop when the mesh
falls below TolMesh.  Bounds are enforced by clipping polls; linear
constraints by rejecting infeasible polls (x0 must be feasible).
Options (struct or name-value): MaxIter, TolMesh, InitialMeshSize.
exitflag 1 = mesh tolerance reached, 0 = MaxIter.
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
            raise EvalError(
                f"patternsearch: {what} ماتریس حقیقی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"patternsearch: {what} نباید NaN یا Inf داشته باشد")
        return a

    def patternsearch(it, a):
        if len(a) < 2:
            raise EvalError(
                "patternsearch دست‌کم دو ورودی می‌خواهد: "
                "[x, fval] = patternsearch(fun, x0)")
        fun = a[0]
        x0a = _matrix(a[1], "x0")
        if x0a.size == 0 or min(x0a.shape) != 1:
            raise EvalError("patternsearch: x0 بردار ناتهی است")
        shape = x0a.shape
        x = x0a.ravel().copy()
        n = len(x)
        args = list(a[2:]) + [None] * (9 - len(a))
        A = b = Aeq = beq = lb = ub = None
        if args[0] is not None and not _empty(args[0]):
            A = _matrix(args[0], "A")
            if A.shape[1] != n or args[1] is None or _empty(args[1]):
                raise EvalError(
                    "patternsearch: A با n ستون و b متناظر لازم است")
            b = _matrix(args[1], "b").ravel()
            if len(b) != A.shape[0]:
                raise EvalError("patternsearch: طول b نمی‌خواند")
        if args[2] is not None and not _empty(args[2]):
            Aeq = _matrix(args[2], "Aeq")
            if Aeq.shape[1] != n or args[3] is None \
                    or _empty(args[3]):
                raise EvalError(
                    "patternsearch: Aeq با n ستون و beq متناظر لازم است")
            beq = _matrix(args[3], "beq").ravel()
            if len(beq) != Aeq.shape[0]:
                raise EvalError("patternsearch: طول beq نمی‌خواند")
        for idx, name in ((4, "lb"), (5, "ub")):
            if args[idx] is not None and not _empty(args[idx]):
                v = _matrix(args[idx], name).ravel()
                if len(v) == 1:
                    v = np.full(n, v[0])
                if len(v) != n:
                    raise EvalError(
                        f"patternsearch: {name} باید {n} مؤلفه باشد")
                if name == "lb":
                    lb = v
                else:
                    ub = v
        if lb is not None and ub is not None and np.any(lb > ub):
            raise EvalError("patternsearch: lb از ub بزرگ‌تر است")
        # Options: struct in position 7, or name-value pairs there.
        opts = {}
        rest = [v for v in args[6:] if v is not None]
        if rest and isinstance(rest[0], StructArray):
            if len(rest) != 1 or rest[0].size != 1:
                raise EvalError("patternsearch: opts یک ساختار است")
            opts = {k.lower(): v
                    for k, v in rest[0].data[0][0].items()}
        elif rest:
            raw = H["name_value"](
                "patternsearch", rest,
                ["MaxIter", "TolMesh", "InitialMeshSize"])
            opts = {k.lower(): v for k, v in raw.items()}
        unknown = set(opts) - {"maxiter", "tolmesh",
                               "initialmeshsize"}
        if unknown:
            raise EvalError(
                "patternsearch: گزینهٔ ناشناخته: "
                + "، ".join(sorted(unknown))
                + "؛ گزینه‌ها MaxIter و TolMesh و InitialMeshSize اند")
        maxiter = 1000 * n
        if "maxiter" in opts:
            mf = float(H["scalar"](opts["maxiter"]))
            if mf != int(mf) or mf < 1:
                raise EvalError(
                    "patternsearch: MaxIter عدد صحیح مثبت است")
            maxiter = int(mf)
        tolmesh = float(H["scalar"](opts["tolmesh"])) \
            if "tolmesh" in opts else 1e-8
        mesh = float(H["scalar"](opts["initialmeshsize"])) \
            if "initialmeshsize" in opts else 1.0
        if tolmesh <= 0 or mesh <= 0:
            raise EvalError(
                "patternsearch: TolMesh و InitialMeshSize مثبت‌اند")

        def feasible(v):
            if lb is not None and np.any(v < lb - 1e-12):
                return False
            if ub is not None and np.any(v > ub + 1e-12):
                return False
            if A is not None and np.any(A @ v > b + 1e-10):
                return False
            if Aeq is not None \
                    and np.any(np.abs(Aeq @ v - beq) > 1e-9):
                return False
            return True

        if not feasible(x):
            raise EvalError(
                "patternsearch: x0 شدنی نیست؛ نقطهٔ آغاز باید همهٔ "
                "قیدها را برآورده کند")
        counter = [0]

        def f(v):
            counter[0] += 1
            if counter[0] > 500000:
                raise EvalError(
                    "patternsearch: شمار ارزیابی تابع از حد گذشت")
            if isinstance(fun, str):
                out = it.call_named(fun, [v.reshape(shape)], 1)
            else:
                try:
                    out = it.call_handle(fun, [v.reshape(shape)], 1)
                except AttributeError:
                    raise EvalError(
                        "patternsearch: تابع دستگیرهٔ تابع (@f) است"
                    ) from None
            arr = H["as_array"](out)
            if not isinstance(arr, np.ndarray) or arr.size != 1 \
                    or np.iscomplexobj(arr):
                raise EvalError(
                    "patternsearch: تابع باید اسکالر حقیقی برگرداند")
            val = float(np.asarray(arr, dtype=float).ravel()[0])
            if math.isnan(val):
                raise EvalError(
                    "patternsearch: تابع NaN برگرداند")
            return val

        fx = f(x)
        exitflag = 0
        iters = 0
        for k in range(1, maxiter + 1):
            iters = k
            # Complete polling over +/- mesh e_i (best improvement).
            best_x, best_f = None, fx
            # Poll directions: coordinate axes plus pairwise diagonals
            # (coordinate polls alone stall on a diagonal constraint
            # boundary, e.g. x1 + x2 >= 2 at (2, 0)).
            dirs = []
            for j in range(n):
                for sgn in (1.0, -1.0):
                    d = np.zeros(n); d[j] = sgn
                    dirs.append(d)
            for i in range(n):
                for j in range(i + 1, n):
                    for si in (1.0, -1.0):
                        for sj in (1.0, -1.0):
                            d = np.zeros(n)
                            d[i], d[j] = si, sj
                            dirs.append(d)
            for d in dirs:
                cand = x + mesh * d
                if lb is not None:
                    cand = np.maximum(cand, lb)
                if ub is not None:
                    cand = np.minimum(cand, ub)
                if np.array_equal(cand, x) or not feasible(cand):
                    continue
                fc = f(cand)
                if fc < best_f - 1e-14 * max(1.0, abs(fx)):
                    best_x, best_f = cand, fc
            if best_x is not None:
                x, fx = best_x, best_f
                mesh *= 2.0
            else:
                mesh *= 0.5
            if mesh < tolmesh:
                exitflag = 1
                break
        fields = ["iterations", "funcCount", "algorithm", "meshsize",
                  "message"]
        row = {"iterations": np.array([[float(iters)]]),
               "funcCount": np.array([[float(counter[0])]]),
               "algorithm": "GPS-complete-poll",
               "meshsize": np.array([[float(mesh)]]),
               "message": "همگرا شد: اندازهٔ مش به TolMesh رسید"
               if exitflag == 1 else "به MaxIter رسید"}
        output = StructArray(fields, [[row]])
        return H["multi_out"](it, [
            x.reshape(shape), np.array([[fx]]),
            np.array([[float(exitflag)]]), output])

    return {"patternsearch": (
        patternsearch,
        "[x, fval, exitflag, output] = patternsearch(fun, x0, A, b, "
        "Aeq, beq, lb, ub, opts)\n"
        "جست‌وجوی مستقیم بی‌مشتق (GPS با رأی‌گیری کامل جهت‌های "
        "محوری و قطری): "
        "برای تابع ناهموار هم کار می‌کند؛ مش در موفقیت دوبرابر و در "
        "شکست نصف می‌شود تا TolMesh. کران‌ها با برش و قیدهای خطی با "
        "رد نقطهٔ ناشدنی اعمال می‌شوند و x0 باید شدنی باشد. گزینه‌ها: "
        "MaxIter و TolMesh و InitialMeshSize.\n"
        "مثال: [x, fval] = patternsearch("
        "@(x) abs(x(1)-1) + abs(x(2)+2), [0; 0]);",
        (-1, 4), "گراف و بهینه‌سازی")}
