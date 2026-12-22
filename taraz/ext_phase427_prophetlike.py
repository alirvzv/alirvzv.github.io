"""Phase 427: prophetlike - piecewise trend + Fourier seasonality.

Additive decomposition in the Prophet style, estimated by
ridge-regularised least squares:
  y_t = (a + b*t + sum_j d_j*max(0, t - tau_j))
        + sum_k [c_k sin(2 pi k t / P) + s_k cos(2 pi k t / P)]
        + e_t.
Changepoints tau_j are spread over the first 80% of the sample;
their slope changes d_j carry the ridge penalty Lambda (the
Gaussian analogue of Prophet's Laplace prior), Fourier terms a
much weaker penalty.  An optional second seasonality
('Period2'/'Fourier2') covers e.g. weekly + yearly patterns.
Intervals widen with horizon through the residual sigma and the
trend extrapolation leverage.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def prophetlike(it, a):
        if not a:
            err("prophetlike یک ورودی می‌خواهد: [fc, info] = "
                "prophetlike(y, 'Period', 12)")
        if text_of(a[0]) is not None:
            err("prophetlike: y بردار عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err("prophetlike: y بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("prophetlike: y باید حقیقی باشد")
            arr = arr.real
        y = arr.ravel().astype(float)
        if not np.all(np.isfinite(y)):
            err("prophetlike: y باید متناهی باشد")
        n = len(y)
        if n < 24:
            err("prophetlike: دست‌کم 24 مشاهده لازم است")
        opts = name_value("prophetlike", list(a[1:]),
                          ["Horizon", "Period", "Fourier",
                           "Changepoints", "Lambda", "Period2",
                           "Fourier2"])

        def opt_int(name, default, lo):
            if name not in opts:
                return default
            try:
                v = float(scalar(opts[name]))
            except EvalError:
                err(f"prophetlike: {name} عدد صحیح دست‌کم {lo} است")
            if v != int(v) or v < lo:
                err(f"prophetlike: {name} عدد صحیح دست‌کم {lo} است")
            return int(v)

        horizon = opt_int("Horizon", 12, 1)
        period = 12.0
        if "Period" in opts:
            try:
                period = float(scalar(opts["Period"]))
            except EvalError:
                err("prophetlike: Period عدد مثبت است")
            if period <= 1:
                err("prophetlike: Period بزرگ‌تر از 1 است")
        fourier = opt_int("Fourier", 3, 0)
        ncp = opt_int("Changepoints", 10, 0)
        period2 = 0.0
        if "Period2" in opts:
            try:
                period2 = float(scalar(opts["Period2"]))
            except EvalError:
                err("prophetlike: Period2 عدد مثبت است")
            if period2 <= 1:
                err("prophetlike: Period2 بزرگ‌تر از 1 است")
        fourier2 = opt_int("Fourier2", 3, 0)
        lam = 1.0
        if "Lambda" in opts:
            try:
                lam = float(scalar(opts["Lambda"]))
            except EvalError:
                err("prophetlike: Lambda عدد نامنفی است")
            if lam < 0 or not np.isfinite(lam):
                err("prophetlike: Lambda عدد نامنفی است")
        if ncp > n // 3:
            err("prophetlike: شمار نقاط تغییر نسبت به طول سری "
                "زیاد است")
        knots = (np.linspace(0.05, 0.8, ncp) * n) if ncp else \
            np.zeros(0)

        def design(t):
            # t: 1-based time index array (float).
            cols = [np.ones(len(t)), t / n]
            for tau in knots:
                cols.append(np.maximum(0.0, t - tau) / n)
            seas_cols = []
            for P, K in ((period, fourier),
                         (period2, fourier2 if period2 else 0)):
                for k in range(1, K + 1):
                    seas_cols.append(np.sin(2 * math.pi * k * t / P))
                    seas_cols.append(np.cos(2 * math.pi * k * t / P))
            trend = np.column_stack(cols)
            seas = np.column_stack(seas_cols) if seas_cols \
                else np.zeros((len(t), 0))
            return trend, seas

        t_all = np.arange(1, n + 1, dtype=float)
        Xtr, Xse = design(t_all)
        X = np.column_stack([Xtr, Xse])
        p_tr = Xtr.shape[1]
        pen = np.zeros(X.shape[1])
        # Ridge scale: hinge coefficients are slope changes per
        # scaled time unit, so the penalty carries var(y)/n to
        # stay commensurate with X'X under rescaling of y.
        pen[2:p_tr] = lam * float(y.var()) / n
        pen[p_tr:] = 1e-6 * n          # near-unpenalised Fourier
        A = X.T @ X + np.diag(pen)
        try:
            beta = np.linalg.solve(A, X.T @ y)
        except np.linalg.LinAlgError:
            err("prophetlike: طرح تکین است؛ Fourier یا "
                "Changepoints را کم کنید")
        trend_c = Xtr @ beta[:p_tr]
        seas_c = Xse @ beta[p_tr:] if Xse.shape[1] else np.zeros(n)
        fitted = trend_c + seas_c
        resid = y - fitted
        dof = max(n - X.shape[1], 1)
        sigma = float(np.sqrt(resid @ resid / dof))
        t_fc = np.arange(n + 1, n + horizon + 1, dtype=float)
        Ftr, Fse = design(t_fc)
        fc_trend = Ftr @ beta[:p_tr]
        fc_seas = Fse @ beta[p_tr:] if Fse.shape[1] \
            else np.zeros(horizon)
        fc = fc_trend + fc_seas
        steps = np.arange(1, horizon + 1, dtype=float)
        # Interval: residual sigma plus trend-uncertainty growth
        # proportional to sqrt(horizon) and slope-change scale.
        slope_changes = beta[2:p_tr] / n
        se = sigma * np.sqrt(1.0 + steps / max(n, 1)
                             + (np.std(slope_changes) * steps
                                / max(sigma, 1e-12)) ** 2
                             if ncp else 1.0 + steps / max(n, 1))
        info = StructArray(
            ["trend", "seasonal", "fitted", "residuals",
             "forecastTrend", "forecastSeasonal", "changepoints",
             "slopeChanges", "sigma", "lower80", "upper80",
             "lower95", "upper95"],
            [[{"trend": trend_c.reshape(-1, 1),
               "seasonal": seas_c.reshape(-1, 1),
               "fitted": fitted.reshape(-1, 1),
               "residuals": resid.reshape(-1, 1),
               "forecastTrend": fc_trend.reshape(-1, 1),
               "forecastSeasonal": fc_seas.reshape(-1, 1),
               "changepoints": knots.reshape(-1, 1),
               "slopeChanges": slope_changes.reshape(-1, 1),
               "sigma": num(sigma),
               "lower80": (fc - 1.2816 * se).reshape(-1, 1),
               "upper80": (fc + 1.2816 * se).reshape(-1, 1),
               "lower95": (fc - 1.96 * se).reshape(-1, 1),
               "upper95": (fc + 1.96 * se).reshape(-1, 1)}]])
        return multi_out(it, [fc.reshape(-1, 1), info])

    return {"prophetlike": (
        prophetlike,
        "[fc, info] = prophetlike(y, 'Period', 12, 'Horizon', 12)\n"
        "تجزیهٔ جمعی به سبک Prophet: روند خطی تکه‌ای با نقاط "
        "تغییر در 80 درصد نخست نمونه و جریمهٔ Ridge روی تغییر "
        "شیب‌ها ('Lambda'، بزرگ‌تر یعنی روند هموارتر) به‌علاوهٔ "
        "فصلی فوریه با دورهٔ Period و 'Fourier' هارمونیک؛ "
        "'Period2' و 'Fourier2' فصلی دوم (مثلاً هفتگی و سالانه) "
        "می‌افزایند. info مؤلفه‌های روند و فصلی درون‌نمونه و "
        "پیش‌بینی، نقاط تغییر و تغییر شیب‌ها و بازه‌های 80 و 95 "
        "درصد را دارد.\n"
        "مثال: t = (1:120)'; [fc, info] = prophetlike("
        "50 + 0.3*t + 6*sin(2*pi*t/12), 'Period', 12, "
        "'Horizon', 12)",
        (-1, 2), "مالی و اقتصادسنجی")}
