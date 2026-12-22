"""Phase 310: step (with characteristics) and initial.

impulse/stepinfo exist (phase 179); the step response itself
was missing. Simulation is exact zero-order-hold via the
matrix exponential of the augmented block, as in lsim.
step's third output is the characteristic struct (rise/
settling/overshoot/peak/steady state). initial is the free
response of a state-space model x' = A x, y = C x.
"""
from scipy.linalg import expm


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def err(msg):
        raise EvalError(msg)

    def poly(name, v):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size == 0:
            err(f"{name}: بردار ضرایب چندجمله‌ای است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            err(f"{name}: ضرایب حقیقی و متناهی‌اند")
        p = arr.ravel().astype(float)
        nz = np.nonzero(p)[0]
        return p[nz[0]:] if len(nz) else np.array([0.0])

    def parse_sys(name, a):
        if a and isinstance(a[0], StructArray):
            s = a[0]
            if s.size != 1 or "Numerator" not in s.fields \
                    or "Denominator" not in s.fields:
                err(f"{name}: سامانه ساختار tf است: "
                    "sys = tf(num, den)")
            d = s.data[0][0]
            return (poly(name, d["Numerator"]),
                    poly(name, d["Denominator"]), a[1:])
        if len(a) >= 2:
            return poly(name, a[0]), poly(name, a[1]), a[2:]
        err(f"{name}: سامانه می‌خواهد: {name}(tf(num, den)) "
            f"یا {name}(num, den)")

    def state_space(num, den):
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

    def time_vector(name, v):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size < 2:
            err(f"{name}: بردار زمان دست‌کم 2 نمونه است")
        t = arr.ravel().astype(float)
        if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            err(f"{name}: زمان باید صعودی و متناهی باشد")
        return t

    def default_time(den):
        poles = np.roots(den) if len(den) > 1 else np.array([])
        decay = [abs(p.real) for p in poles if p.real < -1e-12]
        t_end = 10.0 / min(decay) if decay else 10.0
        return np.linspace(0, min(max(t_end, 1.0), 1e4), 2001)

    def simulate(A, B, C, D, u, t, x0):
        n = A.shape[0]
        x = x0.astype(float).copy()
        y = np.empty(len(t))
        cache = {}
        for k in range(len(t)):
            y[k] = float((C @ x)[0] + D * u[k]) if n \
                else D * u[k]
            if k + 1 < len(t) and n:
                dt = float(t[k + 1] - t[k])
                if dt not in cache:
                    aug = np.zeros((n + 1, n + 1))
                    aug[:n, :n] = A * dt
                    aug[:n, n:] = (B.ravel() * dt).reshape(-1, 1)
                    cache[dt] = expm(aug)
                disc = cache[dt]
                x = disc[:n, :n] @ x + disc[:n, n] * u[k]
        return y

    def info_struct(y, t, final):
        fields = ["RiseTime", "SettlingTime", "Overshoot",
                  "Undershoot", "Peak", "PeakTime",
                  "SteadyState"]
        y0, span = y[0], final - y[0]
        nan = np.array([[np.nan]])
        if span == 0:
            vals = [nan, nan, np.array([[0.0]]),
                    np.array([[0.0]]),
                    np.array([[float(np.max(y))]]),
                    np.array([[float(t[np.argmax(y)])]]),
                    np.array([[float(final)]])]
            return StructArray(fields,
                               [[dict(zip(fields, vals))]])

        def cross(level):
            target = y0 + level * span
            idx = np.nonzero(y >= target)[0] if span > 0 \
                else np.nonzero(y <= target)[0]
            if not len(idx):
                return np.nan
            i = idx[0]
            if i == 0:
                return float(t[0])
            frac = (target - y[i - 1]) / (y[i] - y[i - 1]) \
                if y[i] != y[i - 1] else 0.0
            return float(t[i - 1]
                         + frac * (t[i] - t[i - 1]))

        rise = cross(0.9) - cross(0.1)
        outside = np.nonzero(np.abs(y - final)
                             > 0.02 * abs(span))[0]
        settling = float(t[outside[-1]]) if len(outside) \
            else float(t[0])
        if span > 0:
            pi = int(np.argmax(y))
            over = max(0.0, (y[pi] - final) / abs(span) * 100)
            under = max(0.0, (y0 - np.min(y)) / abs(span) * 100)
        else:
            pi = int(np.argmin(y))
            over = max(0.0, (final - y[pi]) / abs(span) * 100)
            under = max(0.0, (np.max(y) - y0) / abs(span) * 100)
        vals = [np.array([[rise]]), np.array([[settling]]),
                np.array([[over]]), np.array([[under]]),
                np.array([[float(y[pi])]]),
                np.array([[float(t[pi])]]),
                np.array([[float(final)]])]
        return StructArray(fields, [[dict(zip(fields, vals))]])

    def step(it, a):
        num, den, rest = parse_sys("step", a)
        if np.all(den == 0):
            err("step: مخرج صفر است")
        if len(num) > len(den):
            err("step: سامانه ناسره است (درجهٔ صورت از مخرج "
                "بیشتر)")
        if len(rest) > 1:
            err("step(sys) یا step(sys, t)")
        t = time_vector("step", rest[0]) if rest \
            else default_time(den)
        A, B, C, D = state_space(num, den)
        y = simulate(A, B, C, D[0, 0], np.ones(len(t)), t,
                     np.zeros(A.shape[0]))
        poles = np.roots(den) if len(den) > 1 else np.array([])
        if np.all(poles.real < 0) and den[-1] != 0:
            final = float(np.polyval(num, 0)
                          / np.polyval(den, 0))
        else:
            final = float(y[-1])
        return H["multi_out"](it, [y.reshape(-1, 1),
                                   t.reshape(-1, 1),
                                   info_struct(y, t, final)])

    def mat(name, v, what):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or arr.size == 0:
            err(f"{name}: {what} ماتریس عددی ناتهی است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            err(f"{name}: {what} حقیقی و متناهی است")
        return arr.astype(float)

    def initial(it, a):
        if len(a) not in (3, 4):
            err("initial سه یا چهار ورودی می‌خواهد: "
                "[y, t] = initial(A, C, x0, t)")
        A = mat("initial", a[0], "A")
        if A.shape[0] != A.shape[1]:
            err("initial: A مربعی است")
        n = A.shape[0]
        C = mat("initial", a[1], "C")
        if C.shape[1] != n:
            err(f"initial: C باید {n} ستون داشته باشد")
        x0a = mat("initial", a[2], "x0")
        if x0a.size != n or min(x0a.shape) != 1:
            err(f"initial: x0 بردار {n} عضوی است")
        x0 = x0a.ravel()
        if len(a) == 4:
            t = time_vector("initial", a[3])
        else:
            eig = np.linalg.eigvals(A)
            decay = [abs(e.real) for e in eig if e.real < -1e-12]
            t_end = 10.0 / min(decay) if decay else 10.0
            t = np.linspace(0, min(max(t_end, 1.0), 1e4), 2001)
        y = np.empty((len(t), C.shape[0]))
        x = x0.copy()
        cache = {}
        for k in range(len(t)):
            y[k] = C @ x
            if k + 1 < len(t):
                dt = float(t[k + 1] - t[k])
                if dt not in cache:
                    cache[dt] = expm(A * dt)
                x = cache[dt] @ x
        return H["multi_out"](it, [y, t.reshape(-1, 1)])

    cat = "کنترل و سیستم"
    return {
        "step": (step,
                 "[y, t, info] = step(sys)  یا  step(sys, t)\n"
                 "پاسخ پلهٔ واحد سامانهٔ خطی با گسسته‌سازی "
                 "دقیق نگهدارندهٔ مرتبهٔ صفر؛ info مشخصه‌هاست: "
                 "RiseTime و SettlingTime (باند 2 درصد) و "
                 "Overshoot و Undershoot (درصد) و Peak و "
                 "PeakTime و SteadyState. بی‌ t شبکهٔ خودکار "
                 "از قطب کندترین.\n"
                 "مثال: [y, t, info] = step(tf(1, [1 1]), "
                 "0:0.1:5)",
                 (-1, 3), cat),
        "initial": (initial,
                    "[y, t] = initial(A, C, x0, t)\n"
                    "پاسخ آزاد فضای حالت x'=A*x و y=C*x از شرط "
                    "آغازین x0 و ورودی صفر، با نمایی ماتریسی "
                    "دقیق در هر گام. t اختیاری است.\n"
                    "مثال: [y, t] = initial([-1 0; 0 -2], "
                    "[1 1], [1; 0], 0:0.1:3)",
                    (-1, 2), cat),
    }
