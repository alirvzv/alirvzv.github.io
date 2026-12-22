"""Phase 380: delaydde -- delay-coupled network dynamics.

N scalar nodes, dy_i/dt = f(t, y_i, s_i) where the coupling input
s_i = sum_j W_ij * y_j(t - tau_ij) gathers delayed neighbour
states through a weight matrix W and a delay matrix tau (scalar,
vector of per-edge delays, or full matrix).  Method of steps with
adaptive Dormand-Prince RK45, cubic Hermite dense history, and
the step capped by the smallest positive delay.  Zero-delay edges
read the current stage state, so instantaneous coupling is exact.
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
            raise EvalError(f"delaydde: {what} باید بردار عددی "
                            "باشد") from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"delaydde: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"delaydde: {what} باید ماتریس عددی "
                            "باشد") from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"delaydde: {what} ماتریس عددی ناتهی و "
                            "متناهی است")
        return a.astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"delaydde: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"delaydde: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"delaydde: {what} دستگیرهٔ تابع (@f) "
                            "یا نام تابع است") from None

    C = [0, 1/5, 3/10, 4/5, 8/9, 1, 1]
    A = [[], [1/5], [3/40, 9/40], [44/45, -56/15, 32/9],
         [19372/6561, -25360/2187, 64448/6561, -212/729],
         [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
         [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]]
    B5 = [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0]
    B4 = [5179/57600, 0, 7571/16695, 393/640, -92097/339200,
          187/2100, 1/40]

    def delaydde(it, a):
        if len(a) < 6:
            raise EvalError("delaydde شش ورودی می‌خواهد: [t, Y, "
                            "info] = delaydde(@(t,y,s) -y + s, W, "
                            "tau, [0 5], y0, history)")
        fun = a[0]
        w = mat(a[1], "W")
        if w.shape[0] != w.shape[1]:
            raise EvalError("delaydde: W ماتریس مربعی وزن یال‌هاست")
        n = w.shape[0]
        tau_in = mat(a[2], "tau")
        if tau_in.size == 1:
            tau = np.full((n, n), tau_in.ravel()[0])
        elif tau_in.shape == (n, n):
            tau = tau_in
        else:
            raise EvalError("delaydde: tau اسکالر یا ماتریس هم‌اندازهٔ"
                            " W است")
        if np.any(tau < 0):
            raise EvalError("delaydde: تأخیرها نامنفی‌اند")
        tspan = vec(a[3], "tspan")
        if len(tspan) < 2 or tspan[-1] <= tspan[0]:
            raise EvalError("delaydde: tspan بازهٔ رو به جلو "
                            "[t0 tf] است")
        y0 = vec(a[4], "y0")
        if len(y0) != n:
            raise EvalError("delaydde: y0 هم‌اندازهٔ شمار گره‌هاست")
        opts = H["name_value"]("delaydde", a[6:],
                               ["RelTol", "AbsTol", "MaxStep"])
        rtol = scalar(opts["RelTol"], "RelTol") \
            if "RelTol" in opts else 1e-7
        atol = scalar(opts["AbsTol"], "AbsTol") \
            if "AbsTol" in opts else 1e-10
        if rtol <= 0 or atol < 0:
            raise EvalError("delaydde: RelTol مثبت و AbsTol نامنفی "
                            "است")
        t0, tf = float(tspan[0]), float(tspan[-1])
        hist_fun = None
        try:
            hist_const = vec(a[5], "history")
            if len(hist_const) != n:
                raise EvalError("delaydde: history هم‌اندازهٔ شمار "
                                "گره‌هاست")
        except EvalError:
            hist_fun = a[5]
            hist_const = vec(call(it, hist_fun, [num(t0)],
                                  "history"), "history")
            if len(hist_const) != n:
                raise EvalError("delaydde: history هم‌اندازهٔ شمار "
                                "گره‌ها برمی‌گرداند")
        nfev = [0]

        def hist(t):
            if hist_fun is None:
                return hist_const.copy()
            return vec(call(it, hist_fun, [num(t)], "history"),
                       "history")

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
            return ((2*s**3 - 3*s**2 + 1) * nodes_y[lo]
                    + (s**3 - 2*s**2 + s) * h * nodes_yp[lo]
                    + (-2*s**3 + 3*s**2) * nodes_y[hi]
                    + (s**3 - s**2) * h * nodes_yp[hi])

        def rhs(t, y):
            nfev[0] += 1
            # Coupling s_i = sum_j W_ij y_j(t - tau_ij).
            s = np.zeros(n)
            for i in range(n):
                for jidx in range(n):
                    if w[i, jidx] == 0:
                        continue
                    tq = t - tau[i, jidx]
                    if tq <= nodes_t[-1]:
                        s[i] += w[i, jidx] * dense(tq)[jidx]
                    else:
                        s[i] += w[i, jidx] * y[jidx]
            out = np.empty(n)
            for i in range(n):
                v = call(it, fun, [num(t), num(y[i]), num(s[i])],
                         "تابع گره")
                try:
                    arr = np.asarray(H["as_array"](v), dtype=float)
                except Exception:
                    raise EvalError("delaydde: تابع گره باید اسکالر "
                                    "برگرداند") from None
                if arr.size != 1 or not np.isfinite(arr.ravel()[0]):
                    raise EvalError("delaydde: تابع گره باید اسکالر "
                                    "متناهی برگرداند")
                out[i] = arr.ravel()[0]
            return out

        nodes_yp[0] = rhs(t0, y0)
        targets = list(tspan[1:]) if len(tspan) > 2 else None
        max_step = tf - t0
        if "MaxStep" in opts:
            max_step = scalar(opts["MaxStep"], "MaxStep")
            if max_step <= 0:
                raise EvalError("delaydde: MaxStep مثبت است")
        pos = tau[(tau > 0) & (w != 0)]
        cap = float(np.min(pos)) if len(pos) else max_step
        h = min(max_step, (tf - t0) / 50.0, cap)
        t = t0
        y = y0.copy()
        ts = [t0]
        ys = [y0.copy()]
        ti = 0
        nsteps = 0
        nreject = 0
        while t < tf:
            if nsteps + nreject > 500000:
                raise EvalError("delaydde: شمار گام از حد گذشت؛ "
                                "تلرانس را بزرگ‌تر کن")
            limit = targets[ti] if targets is not None else tf
            h = min(h, max_step, cap)
            if t + h > limit:
                h = limit - t
            ks = []
            for st in range(7):
                y_stage = y.copy()
                for jidx in range(st):
                    if A[st][jidx] != 0:
                        y_stage = y_stage + h * A[st][jidx] * ks[jidx]
                ks.append(rhs(t + C[st] * h, y_stage))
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
            "nfev": num(nfev[0]), "solver": "delaydde-RK45",
        }]])
        return multi_out(it, [np.array(ts).reshape(-1, 1),
                              np.array(ys), info])

    return {"delaydde": (
        delaydde,
        "[t, Y, info] = delaydde(@f, W, tau, tspan, y0, history, "
        "'RelTol', 1e-9)\n"
        "شبکهٔ تأخیری: N گرهٔ اسکالر با dy_i/dt = f(t, y_i, s_i) و "
        "ورودی کوپلینگ s_i = sum_j W_ij*y_j(t-tau_ij)؛ W ماتریس وزن "
        "و tau اسکالر یا ماتریس تأخیر یال‌هاست و history بردار ثابت "
        "یا دستگیرهٔ @(t) است. روش گام‌به‌گام RK45 تطبیقی با "
        "تاریخچهٔ متراکم Hermite و سقف گام برابر کوچک‌ترین تأخیر "
        "مثبت؛ یال بی‌تأخیر حالت جاری را می‌خواند.\n"
        "مثال: [t, Y] = delaydde(@(t, y, s) -y + s, [0 0.5; 0.5 0],"
        " 1, [0 5], [1; 0], [1; 0])",
        (-1, 3), "حساب عددی")}
