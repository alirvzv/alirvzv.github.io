"""Phase 238: forecast model selection by AIC and hold-out validation.

Candidate models: mean, naive, simple exponential smoothing, Holt
linear trend, OLS linear trend, AR(1).  AIC/BIC use one-step-ahead
residuals on the training part over a common window; the last
max(3, n/5) points are held out for multi-step validation, and the
chosen model (lowest validation RMSE, AIC breaking near-ties) is
refit on the full series for the horizon forecast.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    names = ["mean", "naive", "ses", "holt", "trend", "ar1"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"forecastsel: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"forecastsel: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0:
            raise EvalError(f"forecastsel: {what} باید بردار ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"forecastsel: {what} نباید NaN یا Inf داشته باشد")
        return a.ravel()

    # Each fitter returns (one-step residuals for t=2..n, forecast fn).
    def _fit_mean(y):
        mu = float(y.mean())
        return y[1:] - mu, lambda h: np.full(h, mu)

    def _fit_naive(y):
        return np.diff(y), lambda h: np.full(h, y[-1])

    def _fit_ses(y):
        best = None
        for alpha in np.arange(0.01, 1.0, 0.01):
            level = y[0]
            sse = 0.0
            for t in range(1, y.size):
                err = y[t] - level
                sse += err * err
                level = alpha * y[t] + (1 - alpha) * level
            if best is None or sse < best[0]:
                best = (sse, alpha, level)
        _, alpha, level = best
        resid = []
        lev = y[0]
        for t in range(1, y.size):
            resid.append(y[t] - lev)
            lev = alpha * y[t] + (1 - alpha) * lev
        return np.array(resid), lambda h: np.full(h, level)

    def _fit_holt(y):
        best = None
        for alpha in np.arange(0.05, 1.0, 0.05):
            for beta in np.arange(0.05, 1.0, 0.05):
                level, trend = y[0], y[1] - y[0]
                sse = 0.0
                for t in range(1, y.size):
                    pred = level + trend
                    err = y[t] - pred
                    sse += err * err
                    new_level = alpha * y[t] + (1 - alpha) * pred
                    trend = beta * (new_level - level) \
                        + (1 - beta) * trend
                    level = new_level
                if best is None or sse < best[0]:
                    best = (sse, alpha, beta, level, trend)
        _, alpha, beta, level, trend = best
        resid = []
        lev, tr = y[0], y[1] - y[0]
        for t in range(1, y.size):
            pred = lev + tr
            resid.append(y[t] - pred)
            new_level = alpha * y[t] + (1 - alpha) * pred
            tr = beta * (new_level - lev) + (1 - beta) * tr
            lev = new_level
        return np.array(resid), lambda h: level + trend * np.arange(
            1, h + 1, dtype=float)

    def _fit_trend(y):
        t = np.arange(1, y.size + 1, dtype=float)
        D = np.column_stack([np.ones_like(t), t])
        coef, *_ = np.linalg.lstsq(D, y, rcond=None)
        resid = (y - D @ coef)[1:]
        return resid, lambda h: coef[0] + coef[1] * np.arange(
            y.size + 1, y.size + h + 1, dtype=float)

    def _fit_ar1(y):
        D = np.column_stack([np.ones(y.size - 1), y[:-1]])
        coef, *_ = np.linalg.lstsq(D, y[1:], rcond=None)
        resid = y[1:] - D @ coef

        def forecast(h):
            out = np.empty(h)
            prev = y[-1]
            for i in range(h):
                prev = coef[0] + coef[1] * prev
                out[i] = prev
            return out
        return resid, forecast

    fitters = [_fit_mean, _fit_naive, _fit_ses, _fit_holt,
               _fit_trend, _fit_ar1]
    # Parameter counts including the error variance.
    k_params = [2, 1, 3, 5, 3, 3]

    def forecastsel(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "forecastsel یک یا دو ورودی می‌خواهد: "
                "forecastsel(y) یا forecastsel(y, horizon)")
        y = _vec(a[0], "y (سری زمانی)")
        if y.size < 12:
            raise EvalError(
                "forecastsel: دست‌کم 12 مشاهده لازم است تا بخش آموزش "
                "و اعتبارسنجی هر دو معنا داشته باشند")
        if y.size > 5000:
            raise EvalError("forecastsel: حداکثر 5000 مشاهده")
        horizon = 3
        if len(a) == 2:
            h = _vec(a[1], "horizon (افق پیش‌بینی)")
            if h.size != 1 or h[0] != round(h[0]) \
                    or not 1 <= h[0] <= 60:
                raise EvalError(
                    "forecastsel: horizon عدد صحیح میان 1 و 60 است")
            horizon = int(h[0])
        n_hold = max(3, y.size // 5)
        train, hold = y[:-n_hold], y[-n_hold:]
        rows = []
        for idx, fit in enumerate(fitters):
            resid, forecast = fit(train)
            m = resid.size
            rss = max(float(resid @ resid), 1e-12)
            aic = m * np.log(rss / m) + 2 * k_params[idx]
            bic = m * np.log(rss / m) + k_params[idx] * np.log(m)
            pred = forecast(n_hold)
            err = hold - pred
            rows.append([float(idx + 1), aic, bic,
                         float(np.sqrt(np.mean(err ** 2))),
                         float(np.mean(np.abs(err)))])
        table = np.array(rows, dtype=float)
        best_aic = int(np.argmin(table[:, 1]))
        # Chosen: lowest validation RMSE; near-ties (relative 1e-6)
        # break toward the lower AIC, i.e. the simpler model.
        rmse = table[:, 3]
        near = np.flatnonzero(
            rmse <= rmse.min() * (1 + 1e-6) + 1e-9)
        chosen = int(near[np.argmin(table[near, 1])])
        _, forecast_full = fitters[chosen](y)
        fc = np.asarray(forecast_full(horizon), dtype=float)
        fields = ["modelNames", "chosen", "chosenName", "bestAIC",
                  "bestValidation", "holdoutSize", "horizon", "forecast"]
        summary = H["StructArray"](fields, [[{
            "modelNames": H["CellArray"]([names]),
            "chosen": np.array([[float(chosen + 1)]]),
            "chosenName": names[chosen],
            "bestAIC": np.array([[float(best_aic + 1)]]),
            "bestValidation": np.array(
                [[float(int(np.argmin(rmse)) + 1)]]),
            "holdoutSize": np.array([[float(n_hold)]]),
            "horizon": np.array([[float(horizon)]]),
            "forecast": fc.reshape(1, -1),
        }]])
        return H["multi_out"](it, [table, fc.reshape(1, -1), summary])

    help_text = (
        "[table, forecast, summary] = forecastsel(y)  یا  "
        "forecastsel(y, horizon)\n"
        "انتخاب مدل پیش‌بینی میان میانگین، نایو، هموارسازی نمایی ساده، "
        "هولت، روند خطی و AR(1): AIC و BIC از باقیمانده‌های یک‌گام "
        "بخش آموزش و RMSE/MAE اعتبارسنجی از پیش‌بینی چندگام بخش پایانی "
        "نگه‌داشته‌شده (دست‌کم 3 نقطه) حساب می‌شود؛ مدل برگزیده کمترین "
        "RMSE اعتبارسنجی را دارد (تساوی نزدیک با AIC کمتر شکسته می‌شود) "
        "و روی کل سری دوباره برازش شده forecast افق خواسته‌شده "
        "(پیش‌فرض 3) را می‌دهد. ستون‌های table: [کد مدل، AIC، BIC، "
        "RMSE اعتبارسنجی، MAE اعتبارسنجی] و نام مدل‌ها در "
        "summary.modelNames است.\n"
        "مثال: [t, f, s] = forecastsel(10 + 2*(1:20), 3)")
    return {"forecastsel": (forecastsel, help_text, (-1, 3),
                            "جعبه‌ابزار مهندسی صنایع")}
