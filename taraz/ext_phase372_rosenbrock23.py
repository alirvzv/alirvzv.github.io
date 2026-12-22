"""Phase 372: rosenbrock23 -- Rosenbrock-Wanner stiff solver.

ode23s already exists (SDIRK); this is the genuine Rosenbrock form
the topic asks for: a two-stage Rosenbrock-Wanner pair of order 3
(gamma = (1 + 1/sqrt(3))/2, alpha21 = 1, gamma21 = 1/2 - 3*gamma,
b = [2/3, 1/3] -- coefficients derived from the order conditions,
R(inf) = -0.73 so stiff modes are damped, not merely bounded).
One LU factorisation of (I - gamma*h*J) serves both stages; the
Jacobian is analytic when given, finite-difference otherwise, and
non-autonomous systems go through the augmented state [t; y] so
df/dt enters exactly.  Error control is by step doubling with
local extrapolation.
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
            raise EvalError(f"rosenbrock23: {what} باید بردار عددی "
                            "باشد") from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"rosenbrock23: {what} بردار عددی ناتهی "
                            "و متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"rosenbrock23: {what} باید اسکالر "
                            "باشد") from None
        if not math.isfinite(x):
            raise EvalError(f"rosenbrock23: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"rosenbrock23: {what} دستگیرهٔ تابع "
                            "(@f) یا نام تابع است") from None

    GAMMA = (1.0 + 1.0 / math.sqrt(3.0)) / 2.0
    G21 = 0.5 - 3.0 * GAMMA

    def rosenbrock23(it, a):
        if len(a) < 3:
            raise EvalError("rosenbrock23 دست‌کم سه ورودی می‌خواهد: "
                            "[t, y, info] = rosenbrock23(@(t,y) "
                            "-1000*y, [0 1], 1)")
        fun = a[0]
        tspan = vec(a[1], "tspan")
        y0 = vec(a[2], "y0")
        if len(tspan) < 2 or tspan[0] == tspan[-1]:
            raise EvalError("rosenbrock23: tspan دست‌کم دو نقطهٔ "
                            "متفاوت می‌خواهد")
        d = np.diff(tspan)
        if np.any(d == 0) or np.any(np.sign(d) != np.sign(d[0])):
            raise EvalError("rosenbrock23: tspan باید یکنواخت باشد")
        opts = H["name_value"](
            "rosenbrock23", a[3:],
            ["RelTol", "AbsTol", "Jacobian", "MaxStep",
             "InitialStep"])
        rtol = scalar(opts["RelTol"], "RelTol") \
            if "RelTol" in opts else 1e-6
        atol = scalar(opts["AbsTol"], "AbsTol") \
            if "AbsTol" in opts else 1e-9
        if rtol <= 0 or atol < 0:
            raise EvalError("rosenbrock23: RelTol مثبت و AbsTol "
                            "نامنفی است")
        n = len(y0)
        nfev = [0]
        njev = [0]

        def rhs(t, y):
            nfev[0] += 1
            out = call(it, fun, [num(t), y.reshape(-1, 1)], "تابع")
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError("rosenbrock23: تابع باید بردار عددی "
                                "برگرداند") from None
            if v.size != n or not np.all(np.isfinite(v)):
                raise EvalError("rosenbrock23: خروجی تابع باید "
                                "هم‌اندازهٔ y0 و متناهی باشد")
            return v.ravel()

        jfun = opts.get("Jacobian")

        def jac(t, y, f0):
            njev[0] += 1
            if jfun is not None:
                out = call(it, jfun, [num(t), y.reshape(-1, 1)],
                           "Jacobian")
                try:
                    j = np.asarray(H["as_array"](out), dtype=float)
                except Exception:
                    raise EvalError("rosenbrock23: Jacobian باید "
                                    "ماتریس عددی برگرداند") from None
                if j.shape != (n, n) or not np.all(np.isfinite(j)):
                    raise EvalError("rosenbrock23: Jacobian ماتریس "
                                    "مربعی هم‌اندازهٔ y0 است")
                return j
            j = np.empty((n, n))
            for k in range(n):
                h = math.sqrt(2.2e-16) * max(abs(y[k]), 1e-6)
                yp = y.copy()
                yp[k] += h
                j[:, k] = (rhs(t, yp) - f0) / h
            return j

        def step(t, y, h):
            """One Rosenbrock step on the augmented state [t; y]."""
            f0 = rhs(t, y)
            j = jac(t, y, f0)
            # df/dt by finite difference (exact for the augmented
            # Jacobian's first column).
            ht = math.sqrt(2.2e-16) * max(abs(t), 1e-6) \
                * (1 if h > 0 else -1)
            ft = (rhs(t + ht, y) - f0) / ht
            m = n + 1
            jaug = np.zeros((m, m))
            jaug[1:, 0] = ft
            jaug[1:, 1:] = j
            w = np.eye(m) - GAMMA * h * jaug
            try:
                lu = np.linalg.solve(w, np.eye(m))
            except np.linalg.LinAlgError:
                raise EvalError("rosenbrock23: ماتریس "
                                "(I - gamma*h*J) تکین شد") from None
            faug = np.concatenate([[1.0], f0])
            k1 = lu @ faug
            ystage = y + h * k1[1:]
            fstage = rhs(t + h * k1[0], ystage)
            rhs2 = np.concatenate([[1.0], fstage]) \
                + h * G21 * (jaug @ k1)
            k2 = lu @ rhs2
            return y + h * ((2.0 / 3.0) * k1[1:]
                            + (1.0 / 3.0) * k2[1:])

        direction = 1.0 if tspan[-1] > tspan[0] else -1.0
        max_step = abs(tspan[-1] - tspan[0])
        if "MaxStep" in opts:
            max_step = scalar(opts["MaxStep"], "MaxStep")
            if max_step <= 0:
                raise EvalError("rosenbrock23: MaxStep مثبت است")
        if "InitialStep" in opts:
            h = direction * scalar(opts["InitialStep"],
                                   "InitialStep")
            if h == 0:
                raise EvalError("rosenbrock23: InitialStep مثبت است")
        else:
            f0 = rhs(tspan[0], y0)
            scale = atol + rtol * np.abs(y0)
            d0 = np.sqrt(np.mean((y0 / scale) ** 2))
            d1 = np.sqrt(np.mean((f0 / scale) ** 2))
            h = direction * (0.01 * d0 / d1 if d0 > 0 and d1 > 0
                             else 1e-6)
            h = direction * min(abs(h), max_step,
                                abs(tspan[-1] - tspan[0]))

        # Output points: exact tspan points when given, else every
        # accepted step.
        targets = list(tspan[1:]) if len(tspan) > 2 else None
        ts = [float(tspan[0])]
        ys = [y0.copy()]
        t = float(tspan[0])
        y = y0.copy()
        nsteps = 0
        nreject = 0
        ti = 0
        while direction * (tspan[-1] - t) > 0:
            if nsteps + nreject > 200000:
                raise EvalError("rosenbrock23: شمار گام از حد گذشت؛ "
                                "تلرانس را بزرگ‌تر کن")
            limit = tspan[-1]
            if targets is not None:
                limit = targets[ti]
            if direction * (t + h - limit) > 0:
                h = limit - t
            y_full = step(t, y, h)
            y_half = step(t + h / 2, step(t, y, h / 2), h / 2)
            err_vec = (y_half - y_full) / 7.0
            scale = atol + rtol * np.maximum(np.abs(y),
                                             np.abs(y_half))
            err = np.sqrt(np.mean((err_vec / scale) ** 2))
            if err <= 1.0 or abs(h) <= 1e-14 * max(1.0, abs(t)):
                t = t + h
                y = y_half + err_vec  # local extrapolation
                nsteps += 1
                if targets is None:
                    ts.append(t)
                    ys.append(y.copy())
                elif t == targets[ti] or \
                        direction * (t - targets[ti]) >= 0:
                    ts.append(float(targets[ti]))
                    ys.append(y.copy())
                    ti += 1
                factor = 5.0 if err == 0 else min(
                    5.0, max(0.2, 0.9 * err ** -0.25))
            else:
                nreject += 1
                factor = max(0.1, 0.9 * err ** -0.25)
            h = direction * min(abs(h) * factor, max_step)
        fields = ["nsteps", "nreject", "nfev", "njev", "solver"]
        info = StructArray(fields, [[{
            "nsteps": num(nsteps), "nreject": num(nreject),
            "nfev": num(nfev[0]), "njev": num(njev[0]),
            "solver": "Rosenbrock23",
        }]])
        return multi_out(it, [np.array(ts).reshape(-1, 1),
                              np.array(ys), info])

    return {"rosenbrock23": (
        rosenbrock23,
        "[t, y, info] = rosenbrock23(@f, tspan, y0, 'Jacobian', "
        "@jac, 'RelTol', 1e-8)\n"
        "حل‌گر سخت روزنبراک–وانر مرتبهٔ ۳ (گونهٔ روزنبراکی ode23s): "
        "دو مرحله با یک تجزیهٔ LU از (I - gamma*h*J)، ژاکوبین "
        "تحلیلی یا تفاضل محدود، جملهٔ df/dt برای دستگاه ناهمگن و "
        "کنترل خطا با گام‌دوتایی و برون‌یابی محلی؛ مدهای سخت میرا "
        "می‌شوند (R بی‌نهایت حدود ‎-0.73‎). tspan بلندتر از دو نقطه "
        "دقیقاً همان زمان‌ها را می‌دهد.\n"
        "مثال: [t, y, info] = rosenbrock23(@(t, y) -1000*y, "
        "[0 1], 1, 'Jacobian', @(t, y) -1000)",
        (-1, 3), "حساب عددی")}
