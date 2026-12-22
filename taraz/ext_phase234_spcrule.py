"""Phase 234: Western Electric rules on a control chart."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"spcrule: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"spcrule: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0:
            raise EvalError(f"spcrule: {what} باید بردار ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"spcrule: {what} نباید NaN یا Inf داشته باشد")
        return a.ravel()

    def _scalar(v, what):
        x = _vec(v, what)
        if x.size != 1:
            raise EvalError(f"spcrule: {what} باید اسکالر باشد")
        return float(x[0])

    def spcrule(it, a):
        if len(a) != 3:
            raise EvalError(
                "spcrule سه ورودی می‌خواهد: spcrule(x, mu, sigma)")
        x = _vec(a[0], "x (نقطه‌های نمودار کنترل)")
        mu = _scalar(a[1], "mu (خط مرکزی)")
        sigma = _scalar(a[2], "sigma (انحراف معیار فرایند)")
        if sigma <= 0:
            raise EvalError("spcrule: sigma باید مثبت باشد")
        z = (x - mu) / sigma
        n = x.size
        flags = np.zeros((n, 4))
        # Rule 1: one point beyond 3 sigma (zone beyond A).
        flags[:, 0] = (np.abs(z) > 3).astype(float)
        # Rule 2: two of three consecutive in zone A or beyond (>2
        # sigma), same side; flagged at the third point.
        for i in range(2, n):
            w = z[i - 2:i + 1]
            if np.sum(w > 2) >= 2 or np.sum(w < -2) >= 2:
                flags[i, 1] = 1.0
        # Rule 3: four of five consecutive in zone B or beyond (>1
        # sigma), same side; flagged at the fifth point.
        for i in range(4, n):
            w = z[i - 4:i + 1]
            if np.sum(w > 1) >= 4 or np.sum(w < -1) >= 4:
                flags[i, 2] = 1.0
        # Rule 4: eight consecutive on the same side of the centre
        # line; a point exactly on the line breaks the run.
        run_pos = run_neg = 0
        for i in range(n):
            run_pos = run_pos + 1 if z[i] > 0 else 0
            run_neg = run_neg + 1 if z[i] < 0 else 0
            if run_pos >= 8 or run_neg >= 8:
                flags[i, 3] = 1.0
        counts = flags.sum(axis=0).reshape(1, 4)
        first = np.zeros((1, 4))
        for r in range(4):
            hit = np.flatnonzero(flags[:, r])
            first[0, r] = float(hit[0] + 1) if hit.size else 0.0
        fields = ["counts", "firstViolation", "anyViolation",
                  "numPoints", "outOfControl"]
        summary = H["StructArray"](fields, [[{
            "counts": counts,
            "firstViolation": first,
            "anyViolation": (flags.sum(axis=1) > 0).astype(float)
                .reshape(1, -1),
            "numPoints": np.array([[float(n)]]),
            "outOfControl": np.array(
                [[1.0 if flags.sum() > 0 else 0.0]]),
        }]])
        return H["multi_out"](it, [flags, z.reshape(1, -1), summary])

    help_text = (
        "[flags, z, summary] = spcrule(x, mu, sigma)\n"
        "قواعد وسترن الکتریک روی نمودار کنترل با خط مرکزی mu و انحراف "
        "معیار sigma: قاعدهٔ 1 یک نقطه بیرون از 3 سیگما؛ قاعدهٔ 2 دو از "
        "سه نقطهٔ پیاپی در ناحیهٔ A یا بیرون آن (بیش از 2 سیگما) در یک "
        "سو؛ قاعدهٔ 3 چهار از پنج نقطهٔ پیاپی در ناحیهٔ B یا بیرون آن "
        "(بیش از 1 سیگما) در یک سو؛ قاعدهٔ 4 هشت نقطهٔ پیاپی در یک سوی "
        "خط مرکزی. flags ماتریس n×4 است و نقض در نقطهٔ کامل‌کنندهٔ قاعده "
        "ثبت می‌شود؛ z نمرهٔ استاندارد هر نقطه و summary شمار و نخستین "
        "نقض هر قاعده (0 یعنی هیچ) را دارد.\n"
        "مثال: [f, z, s] = spcrule([0.2 -0.1 3.5 0.1], 0, 1)")
    return {"spcrule": (spcrule, help_text, (3, 3),
                        "جعبه‌ابزار مهندسی صنایع")}
