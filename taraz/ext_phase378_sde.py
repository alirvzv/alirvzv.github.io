"""Phase 378: sde -- stochastic differential equations.

Euler-Maruyama and Milstein integration of dY = f(t,Y) dt +
g(t,Y) dW with diagonal noise (g has Y's shape, one independent
Brownian motion per component), many paths at once, a fixed seed
for reproducibility, and the Milstein correction
0.5 * g * g' * (dW^2 - dt) with g' by finite difference -- strong
order 1.0 instead of Euler-Maruyama's 0.5.  info reports path
mean/variance at the final time.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"sde: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"sde: {what} بردار عددی ناتهی و متناهی "
                            "است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"sde: {what} باید اسکالر باشد") from None
        if not math.isfinite(x):
            raise EvalError(f"sde: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"sde: {what} دستگیرهٔ تابع (@f) یا نام "
                            "تابع است") from None

    def sde(it, a):
        if len(a) < 5:
            raise EvalError("sde دست‌کم پنج ورودی می‌خواهد: [t, Y, "
                            "info] = sde(@(t,y) 0.1*y, @(t,y) 0.2*y,"
                            " [0 1], 1, 0.001, 'Paths', 1000, "
                            "'Seed', 42, 'Method', 'milstein')")
        drift, diffusion = a[0], a[1]
        tspan = vec(a[2], "tspan")
        y0 = vec(a[3], "y0")
        dt = scalar(a[4], "dt")
        if len(tspan) != 2 or tspan[1] <= tspan[0]:
            raise EvalError("sde: tspan بازهٔ رو به جلو [t0 tf] است")
        if dt <= 0:
            raise EvalError("sde: dt مثبت است")
        opts = H["name_value"]("sde", a[5:],
                               ["Paths", "Seed", "Method"])
        paths = 1
        if "Paths" in opts:
            pf = scalar(opts["Paths"], "Paths")
            if pf != int(pf) or not 1 <= pf <= 100000:
                raise EvalError("sde: Paths عدد صحیح 1 تا 100000 است")
            paths = int(pf)
        seed = None
        if "Seed" in opts:
            sf = scalar(opts["Seed"], "Seed")
            if sf != int(sf) or sf < 0:
                raise EvalError("sde: Seed عدد صحیح نامنفی است")
            seed = int(sf)
        method = "milstein"
        if "Method" in opts:
            mv = H["text_of"](opts["Method"])
            if mv is None or mv.strip().lower() not in (
                    "milstein", "euler"):
                raise EvalError("sde: Method یکی از 'milstein' و "
                                "'euler' است")
            method = mv.strip().lower()
        n = len(y0)
        nsteps = int(math.ceil((tspan[1] - tspan[0]) / dt - 1e-12))
        if nsteps < 1 or nsteps > 2000000:
            raise EvalError("sde: شمار گام (tf-t0)/dt میان 1 و "
                            "2000000 است")
        if nsteps * paths > 20000000:
            raise EvalError("sde: حاصل‌ضرب گام در مسیر از حد گذشت؛ "
                            "dt یا Paths را کم کن")
        h = (tspan[1] - tspan[0]) / nsteps
        rng = np.random.default_rng(seed)

        def coeff(fun, t, y, what):
            out = call(it, fun, [num(t), y.reshape(-1, 1)], what)
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError(f"sde: {what} باید بردار عددی "
                                "برگرداند") from None
            if v.size != n or not np.all(np.isfinite(v)):
                raise EvalError(f"sde: خروجی {what} باید هم‌اندازهٔ "
                                "y0 و متناهی باشد")
            return v.ravel()

        # State: paths x n.  Handles are first tried vectorised
        # over paths (rows of Y), which elementwise handles like
        # @(t,y) 0.2*y support; a shape mismatch falls back to
        # one call per path.
        def coeff_all(fun, t, Ymat, what):
            if paths > 1:
                try:
                    outv = call(it, fun, [num(t), Ymat.copy()], what)
                    v = np.asarray(H["as_array"](outv), dtype=float)
                    if v.shape == (paths, n) and \
                            np.all(np.isfinite(v)):
                        return v
                except Exception:
                    pass
            return np.array([coeff(fun, t, Ymat[p], what)
                             for p in range(paths)])

        Y = np.tile(y0, (paths, 1))
        out = np.empty((nsteps + 1, paths, n))
        out[0] = Y
        sqrt_h = math.sqrt(h)
        for step in range(nsteps):
            t = tspan[0] + step * h
            dw = rng.standard_normal((paths, n)) * sqrt_h
            f = coeff_all(drift, t, Y, "drift")
            g = coeff_all(diffusion, t, Y, "diffusion")
            inc = f * h + g * dw
            if method == "milstein":
                # Diagonal Milstein: dg/dy per component by FD.
                for k in range(n):
                    delta = math.sqrt(2.2e-16) * np.maximum(
                        np.abs(Y[:, k]), 1e-6)
                    Yp = Y.copy()
                    Yp[:, k] += delta
                    gp = coeff_all(diffusion, t, Yp, "diffusion")
                    dg = (gp[:, k] - g[:, k]) / delta
                    inc[:, k] += 0.5 * g[:, k] * dg * (dw[:, k] ** 2
                                                       - h)
            Y = Y + inc
            if not np.all(np.isfinite(Y)):
                raise EvalError("sde: مسیرها واگرا شدند؛ dt را "
                                "کوچک‌تر کن")
            out[step + 1] = Y
        t_out = tspan[0] + h * np.arange(nsteps + 1)
        # Y output: (steps+1) x paths for scalar, else 3-D.
        y_out = out[:, :, 0] if n == 1 else out
        fields = ["mean", "var", "method", "nsteps", "paths"]
        info = StructArray(fields, [[{
            "mean": np.mean(Y, axis=0).reshape(1, -1),
            "var": np.var(Y, axis=0, ddof=1).reshape(1, -1)
            if paths > 1 else np.zeros((1, n)),
            "method": method, "nsteps": num(nsteps),
            "paths": num(paths),
        }]])
        return multi_out(it, [t_out.reshape(-1, 1), y_out, info])

    return {"sde": (
        sde,
        "[t, Y, info] = sde(@drift, @diffusion, tspan, y0, dt, "
        "'Paths', 1000, 'Seed', 42, 'Method', 'milstein')\n"
        "معادلهٔ دیفرانسیل تصادفی dY = f(t,Y)dt + g(t,Y)dW با نویز "
        "قطری (یک حرکت براونی مستقل برای هر مؤلفه): اویلر–مارویاما "
        "با 'euler' و میلشتاین با تصحیح 0.5*g*g'*(dW^2-dt) و مرتبهٔ "
        "قوی ۱ (پیش‌فرض). Seed تکرارپذیری می‌دهد، Y برای حالت "
        "اسکالر ماتریس (گام+۱) در Paths و info میانگین و واریانس "
        "پایانی مسیرهاست؛ دستگیره‌ها می‌توانند روی سطرهای مسیر برداری باشند (مانند @(t,y) 0.2*y).\n"
        "مثال: [t, Y, info] = sde(@(t, y) 0.1*y, @(t, y) 0.2*y, "
        "[0 1], 1, 0.001, 'Paths', 100, 'Seed', 42)",
        (-1, 3), "حساب عددی")}
