"""Phase 379: fracode -- Caputo fractional ODE.

D^alpha y = f(t, y), 0 < alpha <= 1, by the Diethelm-Ford-Freed
Adams-Bashforth-Moulton predictor-corrector (PECE) for the
equivalent Volterra integral equation, with the exact product-
integration weights.  alpha = 1 recovers the classical ABM pair.
The whole history enters every step (that is the nature of the
Caputo derivative), so cost is O(N^2) in the step count.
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
            raise EvalError(f"fracode: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"fracode: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"fracode: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"fracode: {what} باید متناهی باشد")
        return x

    def call(it, fun, args):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError("fracode: تابع دستگیرهٔ تابع (@f) یا نام "
                            "تابع است") from None

    def fracode(it, a):
        if len(a) < 5:
            raise EvalError("fracode پنج ورودی می‌خواهد: [t, y, "
                            "info] = fracode(0.5, @(t,y) -y, [0 1], "
                            "1, 0.001)")
        alpha = scalar(a[0], "alpha")
        if not 0 < alpha <= 1:
            raise EvalError("fracode: alpha میان 0 و 1 است (مشتق "
                            "کاپوتو مرتبهٔ کسری)")
        fun = a[1]
        tspan = vec(a[2], "tspan")
        y0 = vec(a[3], "y0")
        h_req = scalar(a[4], "h")
        if len(tspan) != 2 or tspan[1] <= tspan[0]:
            raise EvalError("fracode: tspan بازهٔ رو به جلو [t0 tf] "
                            "است")
        if h_req <= 0:
            raise EvalError("fracode: گام h مثبت است")
        nsteps = int(math.ceil((tspan[1] - tspan[0]) / h_req - 1e-12))
        if nsteps < 1 or nsteps > 20000:
            raise EvalError("fracode: شمار گام میان 1 و 20000 است "
                            "(هزینهٔ تاریخچه O(N^2) است)")
        h = (tspan[1] - tspan[0]) / nsteps
        n = len(y0)
        nfev = [0]

        def rhs(t, y):
            nfev[0] += 1
            out = call(it, fun, [num(t), y.reshape(-1, 1)])
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError("fracode: تابع باید بردار عددی "
                                "برگرداند") from None
            if v.size != n or not np.all(np.isfinite(v)):
                raise EvalError("fracode: خروجی تابع باید هم‌اندازهٔ "
                                "y0 و متناهی باشد")
            return v.ravel()

        ts = tspan[0] + h * np.arange(nsteps + 1)
        Y = np.empty((nsteps + 1, n))
        F = np.empty((nsteps + 1, n))
        Y[0] = y0
        F[0] = rhs(ts[0], y0)
        # Predictor weights b_j (j = 0..N): (j+1)^alpha - j^alpha.
        j = np.arange(nsteps + 1, dtype=float)
        b = (j + 1) ** alpha - j ** alpha
        # Corrector weights a_j for interior points.
        a_w = ((j + 2) ** (alpha + 1) - 2 * (j + 1) ** (alpha + 1)
               + j ** (alpha + 1))
        coef_p = h ** alpha / math.gamma(alpha + 1)
        coef_c = h ** alpha / math.gamma(alpha + 2)
        for k in range(nsteps):
            # Predictor: y_{k+1}^P = y0 + coef_p * sum b_{k-i} F_i
            weights_p = b[k::-1]
            y_pred = y0 + coef_p * (weights_p @ F[:k + 1])
            f_pred = rhs(ts[k + 1], y_pred)
            # Corrector (Diethelm et al.): weights a_{k-i} on F_i,
            # plus the endpoint term.
            if k == 0:
                # a_{0,1} = 0^(a+1) - (0-a)*1^a = alpha.
                y_next = y0 + coef_c * (alpha * F[0] + f_pred)
            else:
                weights_c = a_w[k - 1::-1] if k >= 1 else np.empty(0)
                # a_{k} endpoint-history weight for F_0:
                ak = (k ** (alpha + 1)
                      - (k - alpha) * (k + 1) ** alpha)
                corr = ak * F[0] \
                    + weights_c @ F[1:k + 1] + f_pred
                y_next = y0 + coef_c * corr
            Y[k + 1] = y_next
            F[k + 1] = rhs(ts[k + 1], y_next)
            if not np.all(np.isfinite(y_next)):
                raise EvalError("fracode: جواب واگرا شد؛ h را "
                                "کوچک‌تر کن")
        fields = ["alpha", "nsteps", "nfev", "solver"]
        info = StructArray(fields, [[{
            "alpha": num(alpha), "nsteps": num(nsteps),
            "nfev": num(nfev[0]), "solver": "ABM-PECE",
        }]])
        return multi_out(it, [ts.reshape(-1, 1), Y, info])

    return {"fracode": (
        fracode,
        "[t, y, info] = fracode(alpha, @f, tspan, y0, h)\n"
        "معادلهٔ دیفرانسیل کسری کاپوتو D^alpha y = f(t,y) با alpha "
        "میان 0 و 1: پیش‌بین–تصحیح‌گر آدامز–باشفورث–مولتون "
        "(Diethelm–Ford–Freed) با وزن‌های دقیق انتگرال‌گیری ضربی؛ "
        "alpha=1 همان ABM کلاسیک است. تاریخچهٔ کامل در هر گام "
        "می‌آید، پس هزینه O(N^2) است و h گام یکنواخت است.\n"
        "مثال: [t, y] = fracode(0.5, @(t, y) -y, [0 1], 1, 0.001)",
        (5, 3), "حساب عددی")}
