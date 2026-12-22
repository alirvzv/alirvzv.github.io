"""Phase 799: Taylor rule and Phillips curve.

[i, stats] = taylorrule(pi, ygap[, rstar, pistar, phi_pi, phi_y])
    i = rstar + pi + phi_pi (pi - pistar) + phi_y ygap, elementwise
    over the pi/ygap paths (percent units).  Defaults rstar = 2,
    pistar = 2, phi_pi = phi_y = 0.5 (Taylor's original).  stats:
    mean/min/max prescribed rate and mean real rate i - pi.

[b, stats] = phillipscurve(pi, unemp[, pie])
    OLS pi = b0 + b1 unemp (+ b2 pie with expected inflation).
    stats: kappa = -b1, nairu = b0/kappa (the unemployment rate at
    which inflation is stable when pie is absent or fully passed
    through), se/t/p, r2.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def vec(name, v):
        a = mat(name, v)
        if min(a.shape) != 1:
            raise EvalError(f"{name}: ورودی بردار است")
        return a.ravel()

    def taylorrule(it, a):
        if not 2 <= len(a) <= 6:
            raise EvalError("taylorrule دو تا شش ورودی می‌خواهد: "
                            "[i, stats] = taylorrule(pi, ygap, rstar, "
                            "pistar, phi_pi, phi_y)")
        pi = vec("taylorrule", a[0])
        ygap = vec("taylorrule", a[1])
        if len(pi) != len(ygap):
            raise EvalError("taylorrule: طول pi و ygap برابر نیست")
        vals = [2.0, 2.0, 0.5, 0.5]
        for i, v in enumerate(a[2:]):
            vals[i] = float(H["scalar"](v))
        rstar, pistar, phi_pi, phi_y = vals
        if not all(np.isfinite(vals)):
            raise EvalError("taylorrule: پارامترها متناهی‌اند")
        rate = rstar + pi + phi_pi * (pi - pistar) + phi_y * ygap
        stats = StructArray(
            ["mean", "min", "max", "realrate"],
            [[{"mean": np.array([[float(np.mean(rate))]]),
               "min": np.array([[float(np.min(rate))]]),
               "max": np.array([[float(np.max(rate))]]),
               "realrate": np.array([[float(np.mean(rate - pi))]])}]])
        return multi_out(it, [rate.reshape(-1, 1), stats])

    def phillipscurve(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError("phillipscurve دو یا سه ورودی می‌خواهد: "
                            "[b, stats] = phillipscurve(pi, unemp, pie)")
        pi = vec("phillipscurve", a[0])
        unemp = vec("phillipscurve", a[1])
        n = len(pi)
        if len(unemp) != n:
            raise EvalError("phillipscurve: طول pi و unemp برابر نیست")
        cols = [np.ones(n), unemp]
        if len(a) >= 3:
            pie = vec("phillipscurve", a[2])
            if len(pie) != n:
                raise EvalError("phillipscurve: طول pie و pi برابر "
                                "نیست")
            cols.append(pie)
        D = np.column_stack(cols)
        m = D.shape[1]
        if n <= m:
            raise EvalError("phillipscurve: مشاهده کم است")
        if np.linalg.matrix_rank(D) < m:
            raise EvalError("phillipscurve: ستون‌ها وابسته‌اند "
                            "(بیکاری ثابت؟)")
        from scipy import stats as _st
        XtX_inv = np.linalg.inv(D.T @ D)
        b = XtX_inv @ (D.T @ pi)
        resid = pi - D @ b
        dof = n - m
        sigma2 = float(resid @ resid) / dof
        se = np.sqrt(np.maximum(np.diag(XtX_inv) * sigma2, 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = np.where(se > 0, b / np.where(se > 0, se, 1), np.inf)
        pval = 2 * _st.t.sf(np.abs(tstat), dof)
        kappa = float(-b[1])
        nairu = float(b[0] / kappa) if kappa != 0 else float("inf")
        tss = float(np.sum((pi - pi.mean()) ** 2))
        r2 = 1 - float(resid @ resid) / tss if tss > 0 else float("nan")
        stats = StructArray(
            ["kappa", "nairu", "se", "t", "p", "r2", "nobs"],
            [[{"kappa": np.array([[kappa]]),
               "nairu": np.array([[nairu]]),
               "se": se.reshape(-1, 1), "t": tstat.reshape(-1, 1),
               "p": pval.reshape(-1, 1), "r2": np.array([[r2]]),
               "nobs": np.array([[float(n)]])}]])
        return multi_out(it, [b.reshape(-1, 1), stats])

    return {
        "taylorrule": (taylorrule,
                       "[i, stats] = taylorrule(pi, ygap, rstar, "
                       "pistar, phi_pi, phi_y)\n"
                       "قاعدهٔ تیلور: نرخ بهرهٔ تجویزی "
                       "i=rstar+pi+phi_pi*(pi-pistar)+phi_y*ygap "
                       "عضوبه‌عضو روی مسیر تورم و شکاف تولید (واحد "
                       "درصد). پیش‌فرض‌ها rstar=2 و pistar=2 و "
                       "phi_pi=phi_y=0.5، قاعدهٔ اصلی تیلور است. "
                       "stats میانگین و کمینه و بیشینهٔ نرخ و میانگین "
                       "نرخ حقیقی i-pi را دارد.\n"
                       "مثال: [i, stats] = taylorrule([2; 4; 6], "
                       "[0; 1; -1])",
                       (6, 2), "مالی و اقتصادسنجی"),
        "phillipscurve": (
            phillipscurve,
            "[b, stats] = phillipscurve(pi, unemp, pie)\n"
            "منحنی فیلیپس: تورم بر ثابت و نرخ بیکاری و ــ اگر داده "
            "شود ــ تورم انتظاری pie با کمترین مربعات رگرس می‌شود. "
            "stats شیب kappa=-b(2)، نرخ بیکاری طبیعی nairu=b(1)/kappa "
            "(بیکاری‌ای که در آن تورم پایدار است)، خطای معیار و p و "
            "R2 را دارد.\n"
            "مثال: [b, stats] = phillipscurve(5 - 0.5*(2:9)' + "
            "0.05*sin((2:9)'), (2:9)')",
            (3, 2), "مالی و اقتصادسنجی"),
    }
