"""Phase 179: stepinfo, lsim, impulse for SISO linear systems.

A system is the struct tf() builds (Numerator/Denominator fields,
phase 180) or, for lsim/impulse, a (num, den) pair. Simulation
is exact zero-order-hold discretisation via the matrix
exponential of the augmented [A B; 0 0] block -- no ODE solver
step-size error, whatever the sample spacing.
"""
from scipy.linalg import expm


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def poly(name, v):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"{name}: بردار ضرایب چندجمله‌ای است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: ضرایب حقیقی و متناهی‌اند")
        p = arr.ravel().astype(float)
        nz = np.nonzero(p)[0]
        return p[nz[0]:] if len(nz) else np.array([0.0])

    def parse_sys(name, a):
        """(num, den, rest) from a tf struct or (num, den)."""
        if a and isinstance(a[0], StructArray):
            s = a[0]
            if s.size != 1 or "Numerator" not in s.fields \
                    or "Denominator" not in s.fields:
                raise EvalError(
                    f"{name}: سامانه ساختار tf است: "
                    "sys = tf(num, den)")
            d = s.data[0][0]
            return (poly(name, d["Numerator"]),
                    poly(name, d["Denominator"]), a[1:])
        if len(a) >= 2:
            return poly(name, a[0]), poly(name, a[1]), a[2:]
        raise EvalError(
            f"{name}: سامانه می‌خواهد: {name}(tf(num, den)) "
            f"یا {name}(num, den)")

    def check_proper(name, num, den):
        if len(num) > len(den):
            raise EvalError(
                f"{name}: سامانه ناسره است (درجهٔ صورت از مخرج "
                "بیشتر) و پاسخ متناهی ندارد")
        if np.all(den == 0):
            raise EvalError(f"{name}: مخرج صفر است")

    def state_space(num, den):
        """Controllable canonical form; returns A, B, C, D."""
        n = len(den) - 1
        if n == 0:
            return (np.zeros((0, 0)), np.zeros((0, 1)),
                    np.zeros((1, 0)),
                    np.array([[num[0] / den[0]]]))
        a = den / den[0]
        b = np.zeros(n + 1)
        b[n + 1 - len(num):] = num / den[0]
        D = b[0]
        A = np.zeros((n, n))
        A[0, :] = -a[1:]
        if n > 1:
            A[1:, :-1] = np.eye(n - 1)
        B = np.zeros((n, 1))
        B[0, 0] = 1.0
        C = (b[1:] - D * a[1:]).reshape(1, -1)
        return A, B, C, np.array([[D]])

    def simulate(num, den, u, t, x0=None):
        A, B, C, D = state_space(num, den)
        n = A.shape[0]
        x = np.zeros(n) if x0 is None else x0.astype(float).copy()
        y = np.empty(len(t))
        for k in range(len(t)):
            y[k] = float(C @ x + D[0, 0] * u[k]) if n \
                else D[0, 0] * u[k]
            if k + 1 < len(t):
                dt = t[k + 1] - t[k]
                if n:
                    aug = np.zeros((n + 1, n + 1))
                    aug[:n, :n] = A * dt
                    aug[:n, n:] = B * dt
                    disc = expm(aug)
                    x = disc[:n, :n] @ x + disc[:n, n] * u[k]
        return y

    def default_time(num, den):
        poles = np.roots(den) if len(den) > 1 else np.array([])
        decay = [abs(p.real) for p in poles if p.real < -1e-12]
        t_end = 10.0 / min(decay) if decay else 10.0
        t_end = min(max(t_end, 1.0), 1e4)
        return np.linspace(0, t_end, 2001)

    def time_vector(name, v):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size < 2:
            raise EvalError(f"{name}: بردار زمان دست‌کم 2 نمونه است")
        t = arr.ravel().astype(float)
        if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise EvalError(
                f"{name}: زمان باید صعودی و متناهی باشد")
        return t

    def step_response(num, den, t):
        return simulate(num, den, np.ones(len(t)), t)

    def info_from(name, y, t, final):
        y0 = y[0]
        span = final - y0
        fields = ["RiseTime", "SettlingTime", "Overshoot",
                  "Undershoot", "Peak", "PeakTime", "SteadyState"]
        nan = np.array([[np.nan]])
        if span == 0:
            vals = [nan, nan, np.array([[0.0]]),
                    np.array([[0.0]]),
                    np.array([[float(np.max(y))]]),
                    np.array([[float(t[np.argmax(y)])]]),
                    np.array([[float(final)]])]
            return StructArray(fields, [[dict(zip(fields, vals))]])

        def cross_time(level):
            target = y0 + level * span
            if span > 0:
                idx = np.nonzero(y >= target)[0]
            else:
                idx = np.nonzero(y <= target)[0]
            if not len(idx) or idx[0] == 0:
                return float(t[idx[0]]) if len(idx) else np.nan
            i = idx[0]
            frac = (target - y[i - 1]) / (y[i] - y[i - 1]) \
                if y[i] != y[i - 1] else 0.0
            return float(t[i - 1] + frac * (t[i] - t[i - 1]))

        rise = cross_time(0.9) - cross_time(0.1)
        band = 0.02 * abs(span)
        outside = np.nonzero(np.abs(y - final) > band)[0]
        settling = float(t[outside[-1]]) if len(outside) \
            else float(t[0])
        if span > 0:
            peak_i = int(np.argmax(y))
            overshoot = max(0.0, (y[peak_i] - final)
                            / abs(span) * 100)
            undershoot = max(0.0, (y0 - np.min(y))
                             / abs(span) * 100)
        else:
            peak_i = int(np.argmin(y))
            overshoot = max(0.0, (final - y[peak_i])
                            / abs(span) * 100)
            undershoot = max(0.0, (np.max(y) - y0)
                             / abs(span) * 100)
        vals = [np.array([[rise]]), np.array([[settling]]),
                np.array([[overshoot]]), np.array([[undershoot]]),
                np.array([[float(y[peak_i])]]),
                np.array([[float(t[peak_i])]]),
                np.array([[float(final)]])]
        return StructArray(fields, [[dict(zip(fields, vals))]])

    def stepinfo(it, a):
        if a and isinstance(a[0], StructArray):
            num, den, rest = parse_sys("stepinfo", a)
            check_proper("stepinfo", num, den)
            t = time_vector("stepinfo", rest[0]) if rest \
                else default_time(num, den)
            if len(rest) > 1:
                raise EvalError(
                    "stepinfo(sys) یا stepinfo(sys, t)")
            y = step_response(num, den, t)
            poles = np.roots(den) if len(den) > 1 else np.array([])
            if np.all(poles.real < 0) and den[-1] != 0:
                final = float(np.polyval(num, 0)
                              / np.polyval(den, 0))
            else:
                final = float(y[-1])
            return info_from("stepinfo", y, t, final)
        if len(a) == 2:
            y_arr = H["as_array"](a[0])
            if isinstance(y_arr, str) or y_arr.ndim != 2 \
                    or min(y_arr.shape) != 1:
                raise EvalError(
                    "stepinfo: یا سامانه یا (y, t) می‌خواهد")
            y = y_arr.ravel().astype(float)
            t = time_vector("stepinfo", a[1])
            if len(y) != len(t):
                raise EvalError(
                    "stepinfo: y و t هم‌طول‌اند "
                    f"({len(y)} در برابر {len(t)})")
            return info_from("stepinfo", y, t, float(y[-1]))
        raise EvalError(
            "stepinfo(sys) یا stepinfo(y, t)")

    def lsim(it, a):
        # lsim(sys, u, t) or lsim(num, den, u, t)
        if a and isinstance(a[0], StructArray):
            num, den, rest = parse_sys("lsim", a)
        elif len(a) == 4:
            num, den, rest = parse_sys("lsim", a)
        else:
            raise EvalError(
                "lsim(sys, u, t) یا lsim(num, den, u, t)")
        check_proper("lsim", num, den)
        if len(rest) != 2:
            raise EvalError("lsim(sys, u, t): u و t هر دو لازم‌اند")
        u_arr = H["as_array"](rest[0])
        if isinstance(u_arr, str) or u_arr.ndim != 2 \
                or min(u_arr.shape) != 1:
            raise EvalError("lsim: u بردار ورودی است")
        u = u_arr.ravel().astype(float)
        t = time_vector("lsim", rest[1])
        if len(u) != len(t):
            raise EvalError(
                f"lsim: u و t هم‌طول‌اند ({len(u)} در برابر "
                f"{len(t)})")
        if not np.all(np.isfinite(u)):
            raise EvalError("lsim: u متناهی است")
        y = simulate(num, den, u, t)
        return H["multi_out"](
            it, [y.reshape(-1, 1), t.reshape(-1, 1)])

    def impulse(it, a):
        num, den, rest = parse_sys("impulse", a)
        check_proper("impulse", num, den)
        if len(num) == len(den):
            raise EvalError(
                "impulse: سامانه دوسره (درجهٔ صورت = مخرج) "
                "پاسخ ضربه‌اش دلتای دیراک دارد و نمونه‌برداری "
                "نمی‌شود؛ صورت را اکیداً سره کن")
        if len(rest) > 1:
            raise EvalError("impulse(sys) یا impulse(sys, t)")
        t = time_vector("impulse", rest[0]) if rest \
            else default_time(num, den)
        _A, B, _C, _D = state_space(num, den)
        y = simulate(num, den, np.zeros(len(t)), t,
                     x0=B.ravel())
        return H["multi_out"](
            it, [y.reshape(-1, 1), t.reshape(-1, 1)])

    cat = "سامانهٔ خطی و کنترل"
    return {
        "stepinfo": (stepinfo,
                     "s = stepinfo(sys)  یا  stepinfo(y, t)\n"
                     "مشخصه‌های پاسخ پله: RiseTime (10 تا 90 درصد)، SettlingTime (باند 2 درصد)، Overshoot و Undershoot (درصد)، Peak و PeakTime و SteadyState. برای سامانه، مقدار نهایی بهرهٔ DC است.\n"
                     "مثال: s = stepinfo(tf(1, [1 1]))",
                     (-1, 1), cat),
        "lsim": (lsim,
                 "[y, t] = lsim(sys, u, t)  یا  lsim(num, den, u, t)\n"
                 "پاسخ سامانهٔ خطی به ورودی دلخواه u در زمان‌های t، با گسسته‌سازی دقیق نگهدارندهٔ مرتبهٔ صفر (نمایی ماتریسی)؛ شرط آغازین صفر.\n"
                 "مثال: [y, t] = lsim(tf(1, [1 1]), ones(1, 5), 0:4)",
                 (-1, 2), cat),
        "impulse": (impulse,
                    "[y, t] = impulse(sys)  یا  impulse(sys, t)\n"
                    "پاسخ ضربهٔ سامانهٔ اکیداً سره: شرط آغازین معادل ضربه و ورودی صفر، با همان گسسته‌سازی دقیق lsim.\n"
                    "مثال: [y, t] = impulse(tf(1, [1 1]), 0:0.5:2)",
                    (-1, 2), cat),
    }
