"""Phase 285: particleswarm -- particle swarm optimization, seeded.

[x, fval, exitflag, output] = particleswarm(fun, nvars, lb, ub, opts)
minimizes fun over the box [lb, ub] (finite bounds required, as in
MATLAB).  Standard PSO with inertia weight decreasing 0.9 -> 0.4,
cognitive/social coefficients 1.5/1.5, velocity clamping to the box
width, and reflecting/clipping positions to the box.  opts (struct
or name-value): SwarmSize, MaxIter, Seed, TolFun.  The same Seed
reproduces the run exactly.  exitflag 1 = TolFun stall reached,
0 = MaxIter reached.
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

    def particleswarm(it, a):
        if len(a) < 2:
            raise EvalError(
                "particleswarm دست‌کم دو ورودی می‌خواهد: "
                "[x, fval] = particleswarm(fun, nvars, lb, ub)")
        fun = a[0]
        nf = float(H["scalar"](a[1]))
        if nf != int(nf) or nf < 1:
            raise EvalError(
                "particleswarm: nvars عدد صحیح مثبت است")
        n = int(nf)
        lb = ub = None
        for idx, name in ((2, "lb"), (3, "ub")):
            if len(a) > idx and not _empty(a[idx]):
                arr = H["as_array"](a[idx])
                if not isinstance(arr, np.ndarray) \
                        or np.iscomplexobj(arr):
                    raise EvalError(
                        f"particleswarm: {name} بردار حقیقی است")
                v = np.asarray(arr, dtype=float).ravel()
                if len(v) == 1:
                    v = np.full(n, v[0])
                if len(v) != n:
                    raise EvalError(
                        f"particleswarm: {name} باید {n} مؤلفه باشد")
                if name == "lb":
                    lb = v
                else:
                    ub = v
        if lb is None or ub is None:
            raise EvalError(
                "particleswarm: کران‌های متناهی lb و ub هر دو لازم‌اند")
        if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
            raise EvalError(
                "particleswarm: کران‌ها باید متناهی باشند")
        if np.any(lb > ub):
            raise EvalError("particleswarm: lb از ub بزرگ‌تر است")
        opts = {}
        rest = a[4:]
        if rest and isinstance(rest[0], StructArray):
            if len(rest) != 1 or rest[0].size != 1:
                raise EvalError("particleswarm: opts یک ساختار است")
            opts = {k.lower(): v
                    for k, v in rest[0].data[0][0].items()}
        elif rest:
            raw = H["name_value"](
                "particleswarm", rest,
                ["SwarmSize", "MaxIter", "Seed", "TolFun"])
            opts = {k.lower(): v for k, v in raw.items()}
        unknown = set(opts) - {"swarmsize", "maxiter", "seed",
                               "tolfun"}
        if unknown:
            raise EvalError(
                "particleswarm: گزینهٔ ناشناخته: "
                + "، ".join(sorted(unknown))
                + "؛ گزینه‌ها SwarmSize و MaxIter و Seed و TolFun اند")
        swarm = max(10, min(100, 10 * n))
        if "swarmsize" in opts:
            sf = float(H["scalar"](opts["swarmsize"]))
            if sf != int(sf) or sf < 2:
                raise EvalError(
                    "particleswarm: SwarmSize عدد صحیح دست‌کم 2 است")
            swarm = int(sf)
        maxiter = 200 * n
        if "maxiter" in opts:
            mf = float(H["scalar"](opts["maxiter"]))
            if mf != int(mf) or mf < 1:
                raise EvalError(
                    "particleswarm: MaxIter عدد صحیح مثبت است")
            maxiter = int(mf)
        seed = 0
        if "seed" in opts:
            sf = float(H["scalar"](opts["seed"]))
            if sf != int(sf) or sf < 0:
                raise EvalError(
                    "particleswarm: Seed عدد صحیح نامنفی است")
            seed = int(sf)
        tolfun = float(H["scalar"](opts["tolfun"])) \
            if "tolfun" in opts else 1e-10
        if tolfun <= 0:
            raise EvalError("particleswarm: TolFun مثبت است")

        counter = [0]

        def f(v):
            counter[0] += 1
            if counter[0] > 1000000:
                raise EvalError(
                    "particleswarm: شمار ارزیابی تابع از حد گذشت")
            if isinstance(fun, str):
                out = it.call_named(fun, [v.reshape(-1, 1)], 1)
            else:
                try:
                    out = it.call_handle(fun, [v.reshape(-1, 1)], 1)
                except AttributeError:
                    raise EvalError(
                        "particleswarm: تابع دستگیرهٔ تابع (@f) است"
                    ) from None
            arr = H["as_array"](out)
            if not isinstance(arr, np.ndarray) or arr.size != 1 \
                    or np.iscomplexobj(arr):
                raise EvalError(
                    "particleswarm: تابع باید اسکالر حقیقی برگرداند")
            val = float(np.asarray(arr, dtype=float).ravel()[0])
            if math.isnan(val):
                raise EvalError("particleswarm: تابع NaN برگرداند")
            return val

        rng = np.random.default_rng(seed)
        width = ub - lb
        X = lb + width * rng.random((swarm, n))
        V = width * (rng.random((swarm, n)) - 0.5)
        F = np.array([f(X[i]) for i in range(swarm)])
        P = X.copy()
        Fp = F.copy()
        g = int(np.argmin(Fp))
        xbest, fbest = P[g].copy(), float(Fp[g])
        exitflag = 0
        iters = 0
        stall = 0
        for k in range(1, maxiter + 1):
            iters = k
            w = 0.9 - 0.5 * (k - 1) / max(1, maxiter - 1)
            r1 = rng.random((swarm, n))
            r2 = rng.random((swarm, n))
            V = w * V + 1.5 * r1 * (P - X) \
                + 1.5 * r2 * (xbest - X)
            V = np.clip(V, -width, width)
            X = np.clip(X + V, lb, ub)
            F = np.array([f(X[i]) for i in range(swarm)])
            better = F < Fp
            P[better] = X[better]
            Fp[better] = F[better]
            g = int(np.argmin(Fp))
            if Fp[g] < fbest - tolfun * max(1.0, abs(fbest)):
                xbest, fbest = P[g].copy(), float(Fp[g])
                stall = 0
            else:
                if Fp[g] < fbest:
                    xbest, fbest = P[g].copy(), float(Fp[g])
                stall += 1
                if stall >= 50:
                    exitflag = 1
                    break
        fields = ["iterations", "funcCount", "algorithm", "message"]
        row = {"iterations": np.array([[float(iters)]]),
               "funcCount": np.array([[float(counter[0])]]),
               "algorithm": "PSO (inertia 0.9->0.4, c1=c2=1.5)",
               "message": "توقف TolFun: بهبود معنادار نماند"
               if exitflag == 1 else "به MaxIter رسید"}
        output = StructArray(fields, [[row]])
        return H["multi_out"](it, [
            xbest.reshape(1, -1), np.array([[fbest]]),
            np.array([[float(exitflag)]]), output])

    return {"particleswarm": (
        particleswarm,
        "[x, fval, exitflag, output] = particleswarm(fun, nvars, "
        "lb, ub, opts)\n"
        "بهینه‌سازی ازدحام ذرات روی جعبهٔ [lb, ub] (کران متناهی "
        "واجب است): وزن اینرسی کاهندهٔ 0.9 تا 0.4 و ضرایب شناختی/"
        "اجتماعی 1.5؛ گزینه‌ها SwarmSize و MaxIter و Seed و TolFun "
        "اند و Seed یکسان اجرا را دقیقاً تکرار می‌کند. x سطر است.\n"
        "مثال: [x, fval] = particleswarm(@(x) sum(x.^2), 2, "
        "[-5 -5], [5 5], 'Seed', 1);",
        (-1, 4), "گراف و بهینه‌سازی")}
