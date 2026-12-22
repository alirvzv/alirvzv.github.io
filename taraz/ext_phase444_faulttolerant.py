"""Phase 444: fault detection and fault-tolerant control.

faulttolerant(A, B, C, K, x0, fault, tFault, T) regulates
xdot = A x + B (u + f), y = C x with u = -K xhat - fhat, where an
augmented observer on [x; f] (fdot = 0) estimates both the state
and the constant actuator bias fault f that switches on at tFault.
Observer poles are placed at the closed-loop poles shifted left by
2 plus one extra at -3 (scipy place_poles on the augmented pair).
The residual r = y - C xhat detects the fault (first crossing of a
threshold set from the pre-fault residual scale) and subtracting
fhat accommodates it, so regulation is recovered.  Returns
[t, x, u, residual, info] with detectTime and faultHat in info.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: ماتریس عددی ناتهی و متناهی لازم است")
        return a

    def scalar(name, v, what):
        try:
            s = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"{name}: {what} باید اسکالر باشد") from None
        if not np.isfinite(s):
            raise EvalError(f"{name}: {what} باید متناهی باشد")
        return s

    def faulttolerant(it, a):
        if len(a) != 8:
            raise EvalError("faulttolerant هشت ورودی می‌خواهد: "
                            "[t, x, u, res, info] = faulttolerant(A, "
                            "B, C, K, x0, fault, tFault, T)")
        A = mat("faulttolerant", a[0])
        if A.shape[0] != A.shape[1]:
            raise EvalError("faulttolerant: A باید مربعی باشد")
        n = A.shape[0]
        B = mat("faulttolerant", a[1])
        C = mat("faulttolerant", a[2])
        K = mat("faulttolerant", a[3])
        xm = mat("faulttolerant", a[4])
        if B.shape != (n, 1) or C.shape != (1, n) or \
                K.shape != (1, n) or xm.size != n:
            raise EvalError("faulttolerant: B و x0 ستونی، C و K سطری "
                            "هم‌اندازهٔ A است")
        b, c, krow = B[:, 0], C[0, :], K[0, :]
        fault = scalar("faulttolerant", a[5], "fault")
        t_fault = scalar("faulttolerant", a[6], "tFault")
        T = scalar("faulttolerant", a[7], "T")
        if T <= 0 or not 0 <= t_fault < T:
            raise EvalError("faulttolerant: T مثبت و tFault در [0,T) است")
        cl_poles = np.linalg.eigvals(A - np.outer(b, krow))
        if np.max(cl_poles.real) >= 0:
            raise EvalError("faulttolerant: K حلقهٔ بسته را پایدار "
                            "نمی‌کند")

        # Augmented observer: z = [x; f], zdot = Aa z + Ba u.
        Aa = np.zeros((n + 1, n + 1))
        Aa[:n, :n] = A
        Aa[:n, n] = b
        Ba = np.concatenate([b, [0.0]])
        Ca = np.concatenate([c, [0.0]])
        obs_poles = np.concatenate([cl_poles - 2.0, [-3.0]])
        from scipy.signal import place_poles
        try:
            L = place_poles(Aa.T, Ca.reshape(-1, 1),
                            obs_poles).gain_matrix.T.ravel()
        except Exception:
            raise EvalError("faulttolerant: سیستم افزوده آشکارپذیر "
                            "نیست؛ عیب از خروجی دیده نمی‌شود") from None

        steps = int(min(400000, max(4000, np.ceil(T / 5e-4))))
        dt = T / steps
        t = np.linspace(0, T, steps + 1)
        x = xm.ravel().copy()
        z = np.concatenate([xm.ravel(), [0.0]])  # xhat(0)=x0
        X = np.zeros((steps + 1, n))
        U = np.zeros(steps + 1)
        RES = np.zeros(steps + 1)
        FHAT = np.zeros(steps + 1)

        def f(state, tt):
            xv, zv = state[:n], state[n:]
            u = -krow @ zv[:n] - zv[n]
            ftrue = fault if tt >= t_fault else 0.0
            res = c @ xv - Ca @ zv
            dx = A @ xv + b * (u + ftrue)
            dz = Aa @ zv + Ba * u + L * res
            return np.concatenate([dx, dz]), u, res

        state = np.concatenate([x, z])
        for k in range(steps + 1):
            X[k] = state[:n]
            _, U[k], RES[k] = f(state, t[k])
            FHAT[k] = state[-1]
            if k == steps:
                break
            d1, _, _ = f(state, t[k])
            d2, _, _ = f(state + dt / 2 * d1, t[k] + dt / 2)
            d3, _, _ = f(state + dt / 2 * d2, t[k] + dt / 2)
            d4, _, _ = f(state + dt * d3, t[k] + dt)
            state = state + dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
            if not np.all(np.isfinite(state)):
                raise EvalError("faulttolerant: شبیه‌سازی واگرا شد")

        pre = RES[t < t_fault] if t_fault > 0 else RES[:1]
        thresh = max(10 * np.max(np.abs(pre[-max(1, len(pre) // 2):])),
                     0.01 * abs(fault), 1e-6)
        after = np.where((t >= t_fault) & (np.abs(RES) > thresh))[0]
        detect = float(t[after[0]]) if len(after) else float("nan")
        fields = ["detectTime", "faultHat", "threshold", "peakResidual",
                  "finalNorm"]
        row = {"detectTime": np.array([[detect]]),
               "faultHat": np.array([[FHAT[-1]]]),
               "threshold": np.array([[thresh]]),
               "peakResidual": np.array([[np.max(np.abs(RES))]]),
               "finalNorm": np.array([[np.linalg.norm(X[-1])]])}
        info = StructArray(fields, [[row]])
        return multi_out(it, [t.reshape(-1, 1), X, U.reshape(-1, 1),
                              RES.reshape(-1, 1), info])

    return {"faulttolerant": (
        faulttolerant,
        "[t, x, u, res, info] = faulttolerant(A, B, C, K, x0, fault, "
        "tFault, T)\n"
        "تشخیص عیب و کنترل تحمل‌پذیر خطا: ناظر افزودهٔ [x;f] حالت و "
        "عیب بایاس عملگر را که در tFault روشن می‌شود برآورد می‌کند، "
        "باقیماندهٔ res عیب را آشکار می‌کند (info.detectTime) و کم‌کردن "
        "برآورد عیب از فرمان، تنظیم را برمی‌گرداند؛ u=-K xhat - fhat.\n"
        "مثال: [t, x, u, res, info] = faulttolerant([0 1; 0 0], "
        "[0; 1], [1 0], [1 1.4], [1; 0], 0.8, 2, 12)",
        (8, 5), "کنترل و سیستم")}
