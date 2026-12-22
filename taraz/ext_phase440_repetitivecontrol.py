"""Phase 440: repetitive control (repetitivecontrol).

repetitivecontrol(A, B, C, r, periods, L, Q[, lead]) tracks the periodic
reference r (one period, P samples) with the discrete plant
x+ = A x + B u, y = C x, using the memory-loop update

    U_{j+1}(k) = Q * (U_j(k) + L * e_j(k+lead mod P))

i.e. last period's input plus a learning correction from last
period's error, lead samples ahead (phase lead matching the plant's
relative degree; default 1),
rolled through a robustness filter factor Q in (0, 1].  The plant
state carries over between periods.  Returns [y, e, info] with y
and e stacked over all periods and per-period RMS error in
info.rmsPerPeriod.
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

    def repetitivecontrol(it, a):
        if len(a) not in (7, 8):
            raise EvalError("repetitivecontrol هفت ورودی می‌خواهد: "
                            "[y, e, info] = repetitivecontrol(A, B, "
                            "C, r, periods, L, Q, lead)")
        A = mat("repetitivecontrol", a[0])
        if A.shape[0] != A.shape[1]:
            raise EvalError("repetitivecontrol: A باید مربعی باشد")
        n = A.shape[0]
        B = mat("repetitivecontrol", a[1])
        C = mat("repetitivecontrol", a[2])
        if B.shape != (n, 1) or C.shape != (1, n):
            raise EvalError("repetitivecontrol: B ستونی و C سطری "
                            "هم‌اندازهٔ A است")
        b, c = B[:, 0], C[0, :]
        rm = mat("repetitivecontrol", a[3])
        if min(rm.shape) != 1 or rm.size < 2:
            raise EvalError("repetitivecontrol: r بردار یک دوره است")
        r = rm.ravel()
        P = len(r)
        try:
            periods = int(H["scalar"](a[4]))
            L = float(H["scalar"](a[5]))
            Q = float(H["scalar"](a[6]))
        except EvalError:
            raise EvalError("repetitivecontrol: periods و L و Q "
                            "اسکالرند") from None
        if periods < 1 or periods > 10000 or P * periods > 2000000:
            raise EvalError("repetitivecontrol: شمار دوره‌ها بیش از "
                            "حد است")
        if L == 0 or not np.isfinite(L):
            raise EvalError("repetitivecontrol: L ناصفر است")
        if not 0 < Q <= 1:
            raise EvalError("repetitivecontrol: Q میان صفر و یک است")
        lead = 1
        if len(a) == 8:
            try:
                lead = int(H["scalar"](a[7]))
            except EvalError:
                raise EvalError("repetitivecontrol: lead عدد صحیح است") \
                    from None
            if lead < 0 or lead >= P:
                raise EvalError("repetitivecontrol: lead میان صفر و "
                                "طول دوره است")

        x = np.zeros(n)
        U = np.zeros(P)
        Y = np.zeros(periods * P)
        E = np.zeros(periods * P)
        rms = np.zeros(periods)
        for j in range(periods):
            yj = np.zeros(P)
            for k in range(P):
                yj[k] = c @ x
                x = A @ x + b * U[k]
            ej = r - yj
            Y[j * P:(j + 1) * P] = yj
            E[j * P:(j + 1) * P] = ej
            rms[j] = np.sqrt(np.mean(ej ** 2))
            U = Q * (U + L * np.roll(ej, -lead))
            if not np.all(np.isfinite(U)):
                raise EvalError("repetitivecontrol: حلقهٔ یادگیری "
                                "واگرا شد؛ L را کوچک کنید")
        fields = ["rmsPerPeriod", "finalRms", "firstRms", "U"]
        row = {"rmsPerPeriod": rms.reshape(-1, 1),
               "finalRms": np.array([[rms[-1]]]),
               "firstRms": np.array([[rms[0]]]),
               "U": U.reshape(-1, 1)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [Y.reshape(-1, 1), E.reshape(-1, 1), info])

    return {"repetitivecontrol": (
        repetitivecontrol,
        "[y, e, info] = repetitivecontrol(A, B, C, r, periods, L, Q, lead)\n"
        "کنترل تکراری برای مرجع دوره‌ای r روی گیاه گسستهٔ x+=Ax+Bu و "
        "y=Cx: فرمان هر دوره از دورهٔ پیش با اصلاح یادگیری L روی خطای "
        "lead نمونه جلوتر (پیش‌فاز متناسب درجهٔ نسبی گیاه، پیش‌فرض ۱) و "
        "فیلتر مقاوم Q ساخته می‌شود؛ خطای RMS هر دوره "
        "در info.rmsPerPeriod است.\n"
        "مثال: r = sin(2*pi*(0:19)/20)'; [y, e, info] = "
        "repetitivecontrol(0.5, 1, 1, r, 30, 0.8, 0.99)",
        (8, 3), "کنترل و سیستم")}
