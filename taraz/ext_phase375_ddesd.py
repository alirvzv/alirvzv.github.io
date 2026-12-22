"""Phase 375: ddesd -- state-dependent delay differential equations.

dde23 (constant lags) already exists; this is the harder sibling
y'(t) = f(t, y, Z) where the delays themselves are a function
tau(t, y) >= 0 given by a handle, so Z(:,k) = y(t - tau_k(t,y)).
Method of steps with an adaptive Dormand-Prince RK45 pair, cubic
Hermite dense history over accepted nodes (derivatives stored),
step size capped by the smallest positive delay so delayed values
never read the unfinished step, and vanishing delays handled by
reading the stage value itself.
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
            raise EvalError(f"ddesd: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"ddesd: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"ddesd: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"ddesd: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"ddesd: {what} دستگیرهٔ تابع (@f) یا "
                            "نام تابع است") from None

    # Dormand-Prince RK45 coefficients.
    C = [0, 1/5, 3/10, 4/5, 8/9, 1, 1]
    A = [[], [1/5], [3/40, 9/40], [44/45, -56/15, 32/9],
         [19372/6561, -25360/2187, 64448/6561, -212/729],
         [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
         [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]]
    B5 = [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0]
    B4 = [5179/57600, 0, 7571/16695, 393/640, -92097/339200,
          187/2100, 1/40]

    def ddesd(it, a):
        if len(a) < 4:
            raise EvalError("ddesd چهار ورودی می‌خواهد: [t, y, info]"
                            " = ddesd(@(t,y,Z) -Z(:,1), @(t,y) 1, 1,"
                            " [0 2])")
        fun, delay_fun, history = a[0], a[1], a[2]
        tspan = vec(a[3], "tspan")
        if len(tspan) < 2 or tspan[-1] <= tspan[0]:
            raise EvalError("ddesd: tspan بازهٔ رو به جلو [t0 tf] "
                            "است")
        opts = H["name_value"]("ddesd", a[4:],
                               ["RelTol", "AbsTol", "MaxStep"])
        rtol = scalar(opts["RelTol"], "RelTol") \
            if "RelTol" in opts else 1e-7
        atol = scalar(opts["AbsTol"], "AbsTol") \
            if "AbsTol" in opts else 1e-10
        if rtol <= 0 or atol < 0:
            raise EvalError("ddesd: RelTol مثبت و AbsTol نامنفی است")
        t0, tf = float(tspan[0]), float(tspan[-1])

        # History: constant vector or handle @(t) y.
        hist_fun = None
        try:
            y0 = vec(history, "history")
        except EvalError:
            hist_fun = history
            y0 = vec(call(it, hist_fun, [num(t0)], "history"),
                     "history")
        n = len(y0)
        nfev = [0]

        def hist(t):
            if hist_fun is None:
                return y0.copy()
            v = vec(call(it, hist_fun, [num(t)], "history"),
                    "history")
            if len(v) != n:
                raise EvalError("ddesd: history باید هم‌اندازهٔ y0 "
                                "برگرداند")
            return v

        # Accepted nodes for Hermite dense history.
        nodes_t = [t0]
        nodes_y = [y0.copy()]
        nodes_yp = [None]

        def dense(tq):
            if tq <= t0:
                return hist(tq)
            if tq >= nodes_t[-1]:
                return nodes_y[-1].copy()
            lo, hi = 0, len(nodes_t) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if nodes_t[mid] <= tq:
                    lo = mid
                else:
                    hi = mid
            h = nodes_t[hi] - nodes_t[lo]
            s = (tq - nodes_t[lo]) / h
            h00 = 2*s**3 - 3*s**2 + 1
            h10 = s**3 - 2*s**2 + s
            h01 = -2*s**3 + 3*s**2
            h11 = s**3 - s**2
            return (h00 * nodes_y[lo] + h10 * h * nodes_yp[lo]
                    + h01 * nodes_y[hi] + h11 * h * nodes_yp[hi])

        def delays(t, y):
            out = call(it, delay_fun, [num(t), y.reshape(-1, 1)],
                       "تأخیر")
            tau = vec(out, "تأخیر")
            if np.any(tau < 0):
                raise EvalError("ddesd: تأخیرها نامنفی‌اند")
            return tau

        def rhs(t, y, stage_t=None):
            nfev[0] += 1
            tau = delays(t, y)
            z = np.empty((n, len(tau)))
            for k in range(len(tau)):
                tq = t - tau[k]
                if tq <= nodes_t[-1]:
                    z[:, k] = dense(tq)
                else:
                    # Vanishing delay inside the current step: the
                    # stage value is the consistent reading.
                    z[:, k] = y
            out = call(it, fun, [num(t), y.reshape(-1, 1), z],
                       "تابع")
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError("ddesd: تابع باید بردار عددی "
                                "برگرداند") from None
            if v.size != n or not np.all(np.isfinite(v)):
                raise EvalError("ddesd: خروجی تابع باید هم‌اندازهٔ "
                                "y0 و متناهی باشد")
            return v.ravel()

        nodes_yp[0] = rhs(t0, y0)
        targets = list(tspan[1:]) if len(tspan) > 2 else None
        max_step = tf - t0
        if "MaxStep" in opts:
            max_step = scalar(opts["MaxStep"], "MaxStep")
            if max_step <= 0:
                raise EvalError("ddesd: MaxStep مثبت است")
        tau0 = delays(t0, y0)
        pos = tau0[tau0 > 0]
        h = min(max_step, (tf - t0) / 50.0,
                float(np.min(pos)) if len(pos) else max_step)
        t = t0
        y = y0.copy()
        ts = [t0]
        ys = [y0.copy()]
        ti = 0
        nsteps = 0
        nreject = 0
        while t < tf:
            if nsteps + nreject > 500000:
                raise EvalError("ddesd: شمار گام از حد گذشت؛ تلرانس "
                                "را بزرگ‌تر کن")
            limit = targets[ti] if targets is not None else tf
            # Cap by smallest positive delay at the current state.
            # A delay that vanishes only at this instant (pantograph
            # tau=t/2 at t=0) must still cap the first step, or the
            # stage would read itself instead of the delayed value;
            # probe slightly ahead to tell that from tau == 0.
            tau = delays(t, y)
            pos = tau[tau > 1e-14]
            if len(pos):
                cap = float(np.min(pos))
            else:
                probe = delays(t + (tf - t0) * 1e-4, y)
                ppos = probe[probe > 1e-14]
                cap = max(float(np.min(ppos)), (tf - t0) * 1e-6) \
                    if len(ppos) else max_step
            h = min(h, max_step, cap if cap > 0 else max_step)
            if t + h > limit:
                h = limit - t
            ks = []
            for s in range(7):
                ys_stage = y.copy()
                for j in range(s):
                    if A[s][j] != 0:
                        ys_stage = ys_stage + h * A[s][j] * ks[j]
                ks.append(rhs(t + C[s] * h, ys_stage))
            y5 = y + h * sum(B5[s] * ks[s] for s in range(7))
            y4 = y + h * sum(B4[s] * ks[s] for s in range(7))
            scale = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
            err = np.sqrt(np.mean(((y5 - y4) / scale) ** 2))
            if err <= 1.0 or h <= 1e-14 * max(1.0, abs(t)):
                t = t + h
                y = y5
                nsteps += 1
                nodes_t.append(t)
                nodes_y.append(y.copy())
                nodes_yp.append(ks[6].copy())
                if targets is None:
                    ts.append(t)
                    ys.append(y.copy())
                elif t >= targets[ti]:
                    ts.append(float(targets[ti]))
                    ys.append(y.copy())
                    ti += 1
                factor = 5.0 if err == 0 else min(
                    5.0, max(0.2, 0.9 * err ** -0.2))
            else:
                nreject += 1
                factor = max(0.1, 0.9 * err ** -0.2)
            h = h * factor
        fields = ["nsteps", "nreject", "nfev", "solver"]
        info = StructArray(fields, [[{
            "nsteps": num(nsteps), "nreject": num(nreject),
            "nfev": num(nfev[0]), "solver": "ddesd-RK45",
        }]])
        return multi_out(it, [np.array(ts).reshape(-1, 1),
                              np.array(ys), info])

    return {"ddesd": (
        ddesd,
        "[t, y, info] = ddesd(@f, @delay, history, tspan, "
        "'RelTol', 1e-9)\n"
        "معادلهٔ تأخیری با تأخیر وابسته به حالت (گونهٔ سخت‌تر "
        "dde23): y' = f(t,y,Z) که ستون‌های Z مقدار y(t-tau_k(t,y)) "
        "و delay دستگیرهٔ @(t,y) با بردار تأخیرهای نامنفی است؛ "
        "history بردار ثابت یا دستگیرهٔ @(t) است. روش گام‌به‌گام "
        "RK45 تطبیقی با تاریخچهٔ متراکم Hermite و سقف گام برابر "
        "کوچک‌ترین تأخیر مثبت؛ تأخیر صفرشونده هم رواست.\n"
        "مثال: [t, y] = ddesd(@(t, y, Z) -Z(:, 1), @(t, y) 1, 1, "
        "[0 2])",
        (-1, 3), "حساب عددی")}
