"""Phase 373: ode15i -- fully implicit DAE  F(t, y, y') = 0.

Two-stage Radau IIA collocation (order 3, L-stable, stiffly
accurate -- the right family for index-1 DAEs) with a full Newton
iteration on the stage derivatives, finite-difference Jacobians
dF/dy and dF/dy', step-doubling error control with extrapolation,
and a consistent-initialisation check: F(t0, y0, yp0) must vanish,
otherwise the call errors in Persian instead of drifting.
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
            raise EvalError(f"ode15i: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"ode15i: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"ode15i: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"ode15i: {what} باید متناهی باشد")
        return x

    def call(it, fun, args):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError("ode15i: تابع دستگیرهٔ تابع (@f) یا نام "
                            "تابع است") from None

    # Radau IIA, 2 stages.
    C = np.array([1.0 / 3.0, 1.0])
    A = np.array([[5.0 / 12.0, -1.0 / 12.0],
                  [3.0 / 4.0, 1.0 / 4.0]])

    def ode15i(it, a):
        if len(a) < 4:
            raise EvalError("ode15i چهار ورودی می‌خواهد: "
                            "[t, y, yp, info] = ode15i(@(t,y,yp) "
                            "yp + y, [0 1], 1, -1)")
        fun = a[0]
        tspan = vec(a[1], "tspan")
        y0 = vec(a[2], "y0")
        yp0 = vec(a[3], "yp0")
        if len(yp0) != len(y0):
            raise EvalError("ode15i: y0 و yp0 هم‌اندازه‌اند")
        if len(tspan) < 2 or tspan[0] == tspan[-1]:
            raise EvalError("ode15i: tspan دست‌کم دو نقطهٔ متفاوت "
                            "می‌خواهد")
        d = np.diff(tspan)
        if np.any(d == 0) or np.any(np.sign(d) != np.sign(d[0])):
            raise EvalError("ode15i: tspan باید یکنواخت باشد")
        opts = H["name_value"]("ode15i", a[4:],
                               ["RelTol", "AbsTol", "MaxStep"])
        rtol = scalar(opts["RelTol"], "RelTol") \
            if "RelTol" in opts else 1e-7
        atol = scalar(opts["AbsTol"], "AbsTol") \
            if "AbsTol" in opts else 1e-10
        if rtol <= 0 or atol < 0:
            raise EvalError("ode15i: RelTol مثبت و AbsTol نامنفی است")
        n = len(y0)
        nfev = [0]

        def resid(t, y, yp):
            nfev[0] += 1
            out = call(it, fun, [num(t), y.reshape(-1, 1),
                                 yp.reshape(-1, 1)])
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError("ode15i: تابع باید بردار عددی "
                                "برگرداند") from None
            if v.size != n or not np.all(np.isfinite(v)):
                raise EvalError("ode15i: خروجی تابع باید هم‌اندازهٔ "
                                "y0 و متناهی باشد")
            return v.ravel()

        r0 = resid(tspan[0], y0, yp0)
        scale0 = atol + rtol * np.maximum(np.abs(y0), np.abs(yp0))
        if np.max(np.abs(r0) / np.maximum(scale0, 1e-12)) > 1e4 \
                and np.max(np.abs(r0)) > 1e-6:
            raise EvalError(
                "ode15i: شرط آغازین سازگار نیست: F(t0,y0,yp0) باید "
                "صفر باشد؛ yp0 را چنان بده که مانده صفر شود")

        def step(t, y, yp, h):
            """One Radau step; returns (y1, yp1). Newton on K."""
            k = np.tile(yp, (2, 1))  # stage derivatives
            for _ in range(50):
                stages = y + h * (A @ k)
                r = np.concatenate([
                    resid(t + C[i] * h, stages[i], k[i])
                    for i in range(2)])
                if np.max(np.abs(r)) < 1e-12:
                    break
                # FD Jacobian of the 2n residual wrt K (2n x 2n).
                jac = np.empty((2 * n, 2 * n))
                for col in range(2 * n):
                    i, j = divmod(col, n)
                    delta = math.sqrt(2.2e-16) * max(abs(k[i, j]),
                                                      1e-6)
                    kp = k.copy()
                    kp[i, j] += delta
                    sp = y + h * (A @ kp)
                    rp = np.concatenate([
                        resid(t + C[s] * h, sp[s], kp[s])
                        for s in range(2)])
                    jac[:, col] = (rp - r) / delta
                try:
                    dk = np.linalg.solve(jac, -r)
                except np.linalg.LinAlgError:
                    raise EvalError(
                        "ode15i: ژاکوبین نیوتن تکین شد؛ مسئله شاید "
                        "شاخص بالاتر از ۱ دارد یا گام بزرگ است") \
                        from None
                # Damped Newton: halve while the residual grows.
                lam = 1.0
                base = np.max(np.abs(r))
                while lam > 1e-4:
                    kn = k + lam * dk.reshape(2, n)
                    sn = y + h * (A @ kn)
                    rn = np.concatenate([
                        resid(t + C[s] * h, sn[s], kn[s])
                        for s in range(2)])
                    if np.max(np.abs(rn)) < base or lam == 1.0 \
                            and np.max(np.abs(rn)) < 1e-10:
                        break
                    lam /= 2.0
                k = k + lam * dk.reshape(2, n)
                if np.max(np.abs(lam * dk)) < 1e-13:
                    break
            else:
                raise EvalError("ode15i: نیوتن همگرا نشد؛ گام را "
                                "کوچک‌تر یا حدس را بهتر کن")
            y1 = y + h * (A[1] @ k)  # stiffly accurate: Y_2
            return y1, k[1].copy()

        direction = 1.0 if tspan[-1] > tspan[0] else -1.0
        max_step = abs(tspan[-1] - tspan[0])
        if "MaxStep" in opts:
            max_step = scalar(opts["MaxStep"], "MaxStep")
            if max_step <= 0:
                raise EvalError("ode15i: MaxStep مثبت است")
        targets = list(tspan[1:]) if len(tspan) > 2 else None
        ts = [float(tspan[0])]
        ys = [y0.copy()]
        yps = [yp0.copy()]
        t = float(tspan[0])
        y = y0.copy()
        yp = yp0.copy()
        h = direction * min(max_step,
                            abs(tspan[-1] - tspan[0]) / 20.0)
        nsteps = 0
        nreject = 0
        ti = 0
        while direction * (tspan[-1] - t) > 0:
            if nsteps + nreject > 100000:
                raise EvalError("ode15i: شمار گام از حد گذشت؛ "
                                "تلرانس را بزرگ‌تر کن")
            limit = targets[ti] if targets is not None else tspan[-1]
            if direction * (t + h - limit) > 0:
                h = limit - t
            try:
                y_full, _ = step(t, y, yp, h)
                y_mid, yp_mid = step(t, y, yp, h / 2)
                y_half, yp_half = step(t + h / 2, y_mid, yp_mid,
                                       h / 2)
            except EvalError:
                if abs(h) < 1e-13 * max(1.0, abs(t)):
                    raise
                h /= 4.0
                nreject += 1
                continue
            err_vec = (y_half - y_full) / 7.0  # order 3
            scale = atol + rtol * np.maximum(np.abs(y),
                                             np.abs(y_half))
            err = np.sqrt(np.mean((err_vec / scale) ** 2))
            if err <= 1.0:
                t = t + h
                y = y_half + err_vec
                yp = yp_half
                nsteps += 1
                if targets is None:
                    ts.append(t)
                    ys.append(y.copy())
                    yps.append(yp.copy())
                elif direction * (t - targets[ti]) >= 0:
                    ts.append(float(targets[ti]))
                    ys.append(y.copy())
                    yps.append(yp.copy())
                    ti += 1
                factor = 4.0 if err == 0 else min(
                    4.0, max(0.2, 0.9 * err ** -0.25))
            else:
                nreject += 1
                factor = max(0.1, 0.9 * err ** -0.25)
            h = direction * min(abs(h) * factor, max_step)
        fields = ["nsteps", "nreject", "nfev", "solver"]
        info = StructArray(fields, [[{
            "nsteps": num(nsteps), "nreject": num(nreject),
            "nfev": num(nfev[0]), "solver": "RadauIIA-2",
        }]])
        return multi_out(it, [np.array(ts).reshape(-1, 1),
                              np.array(ys), np.array(yps), info])

    return {"ode15i": (
        ode15i,
        "[t, y, yp, info] = ode15i(@F, tspan, y0, yp0, 'RelTol', "
        "1e-9)\n"
        "معادلهٔ دیفرانسیل–جبری کاملاً ضمنی F(t,y,y') = 0 برای "
        "دستگاه شاخص ۱: هم‌مکانی Radau IIA دومرحله‌ای مرتبهٔ ۳ "
        "(L-stable و سخت‌دقیق) با نیوتن کامل و ژاکوبین تفاضل محدود "
        "نسبت به y و y'، کنترل خطا با گام‌دوتایی. شرط آغازین باید "
        "سازگار باشد (F(t0,y0,yp0) = 0) وگرنه خطا می‌دهد؛ خروجی yp "
        "مشتق در هر زمان است و tspan بلندتر از دو نقطه دقیقاً همان "
        "زمان‌ها را می‌دهد.\n"
        "مثال: [t, y] = ode15i(@(t, y, yp) yp + y, [0 1], 1, -1)",
        (-1, 4), "حساب عددی")}
