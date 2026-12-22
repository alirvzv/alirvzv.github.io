"""Phase 814: renewableforecast -- AR forecast of renewable power.

renewableforecast(series, horizon, order, capacity) fits an
AR(p) model with intercept by least squares (order 0 selects p in
1..5 by AIC; default order 2) and forecasts recursively,
clipping at zero for non-negative series and at the optional
capacity.  Skill is measured honestly by rolling-origin
backtesting over the last origins: pooled multi-step MAE/RMSE of
the AR model against persistence.  Prediction intervals use the
AR psi weights and the residual sigma.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def fit_ar(y, p):
        # OLS with intercept on rows t = p..len(y)-1.
        rows = len(y) - p
        x = np.ones((rows, p + 1))
        for j in range(p):
            x[:, j + 1] = y[p - 1 - j:len(y) - 1 - j]
        coef, *_ = np.linalg.lstsq(x, y[p:], rcond=None)
        resid = y[p:] - x @ coef
        return coef, resid

    def forecast_from(history, coef, horizon):
        p = len(coef) - 1
        buf = list(history[-p:]) if p else []
        out = []
        for _ in range(horizon):
            nxt = coef[0] + sum(coef[j + 1] * buf[-1 - j]
                                for j in range(p))
            out.append(nxt)
            buf.append(nxt)
        return np.array(out)

    def renewableforecast(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "renewableforecast دو تا چهار ورودی می‌خواهد: "
                "[fc, info] = renewableforecast(series, horizon, "
                "order, capacity)")
        try:
            series = np.asarray(H["as_array"](a[0]), dtype=float)
            horizon = float(H["scalar"](a[1]))
        except (EvalError, TypeError, ValueError):
            raise EvalError("renewableforecast: ورودی‌ها "
                            "عددی‌اند") from None
        if series.size == 0 or min(series.shape) != 1 \
                or not np.all(np.isfinite(series)):
            raise EvalError("renewableforecast: series بردار "
                            "توان تاریخی متناهی است")
        series = series.ravel()
        if len(series) > 10000:
            raise EvalError("renewableforecast: سری بیش از "
                            "۱۰۰۰۰ نقطه پذیرفته نیست")
        if horizon != int(horizon) or not 1 <= horizon <= 168:
            raise EvalError("renewableforecast: horizon عدد "
                            "صحیح ۱ تا ۱۶۸ گام است")
        horizon = int(horizon)
        order = 2
        if len(a) >= 3:
            try:
                order = float(H["scalar"](a[2]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("renewableforecast: order "
                                "اسکالر است") from None
            if order != int(order) or not 0 <= order <= 10:
                raise EvalError(
                    "renewableforecast: order عدد صحیح ۰ تا ۱۰ "
                    "است (۰ یعنی گزینش با AIC)")
            order = int(order)
        capacity = None
        if len(a) == 4:
            try:
                capacity = float(H["scalar"](a[3]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("renewableforecast: capacity "
                                "اسکالر است") from None
            if not math.isfinite(capacity) or capacity <= 0:
                raise EvalError("renewableforecast: capacity "
                                "توان نامی مثبت است")
        if len(series) < 30:
            raise EvalError(
                "renewableforecast: دست‌کم ۳۰ نقطهٔ تاریخی برای "
                "برازش و پس‌آزمایی لازم است")
        if order == 0:
            best = None
            for p in range(1, 6):
                _coef, resid = fit_ar(series, p)
                rss = float(resid @ resid)
                aic = len(resid) * math.log(max(rss, 1e-300)
                                            / len(resid)) \
                    + 2 * (p + 1)
                if best is None or aic < best[0]:
                    best = (aic, p)
            order = best[1]
        coef, resid = fit_ar(series, order)
        dof = max(len(resid) - order - 1, 1)
        sigma = math.sqrt(float(resid @ resid) / dof)
        fc = forecast_from(series, coef, horizon)
        lo_clip = 0.0 if series.min() >= 0 else -np.inf
        hi_clip = capacity if capacity is not None else np.inf
        fc = np.clip(fc, lo_clip, hi_clip)
        # Psi weights for forecast-error variance by horizon.
        psi = np.zeros(horizon)
        psi[0] = 1.0
        for h in range(1, horizon):
            psi[h] = sum(coef[j + 1] * psi[h - 1 - j]
                         for j in range(min(order, h)))
        half = 1.96 * sigma * np.sqrt(np.cumsum(psi ** 2))
        lower = np.clip(fc - half, lo_clip, hi_clip)
        upper = np.clip(fc + half, lo_clip, hi_clip)
        # Rolling-origin backtest on the last origins.
        origins = min(50, len(series) - horizon - order - 10)
        err_model, err_pers = [], []
        if origins >= 5:
            for k in range(origins):
                cut = len(series) - horizon - k
                train, actual = series[:cut], series[cut:
                                                     cut + horizon]
                c_k, _r = fit_ar(train, order)
                pred = np.clip(forecast_from(train, c_k, horizon),
                               lo_clip, hi_clip)
                err_model.extend(pred - actual)
                err_pers.extend(np.full(horizon, train[-1])
                                - actual)
            err_model = np.array(err_model)
            err_pers = np.array(err_pers)
            mae = float(np.mean(np.abs(err_model)))
            rmse = float(np.sqrt(np.mean(err_model ** 2)))
            p_mae = float(np.mean(np.abs(err_pers)))
            p_rmse = float(np.sqrt(np.mean(err_pers ** 2)))
        else:
            mae = rmse = p_mae = p_rmse = 0.0
        skill = 1.0 - rmse / p_rmse if p_rmse > 0 else 0.0
        row = {
            "order": num(order),
            "coefficients": coef.reshape(1, -1),
            "sigma": num(sigma),
            "lower": lower.reshape(1, -1),
            "upper": upper.reshape(1, -1),
            "mae": num(mae),
            "rmse": num(rmse),
            "persistenceMae": num(p_mae),
            "persistenceRmse": num(p_rmse),
            "skill": num(skill),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [fc.reshape(-1, 1), info])

    return {
        "renewableforecast": (
            renewableforecast,
            "[fc, info] = renewableforecast(series, horizon, "
            "order, capacity)\n"
            "پیش‌بینی توان تجدیدپذیر با مدل خودرگرسیو AR(p) و "
            "عرض از مبدأ، برازش کمترین مربعات روی series تاریخی و "
            "پیش‌بینی بازگشتی horizon گام؛ order پیش‌فرض ۲ و صفر "
            "یعنی گزینش مرتبهٔ ۱ تا ۵ با AIC و capacity اختیاری "
            "سقف توان نامی است (کف صفر برای سری نامنفی). مهارت با "
            "پس‌آزمایی غلتان روی مبدأهای پایانی سنجیده می‌شود: "
            "MAE و RMSE چندگامی مدل در برابر ماندگاری و skill "
            "نسبی آن. fc پیش‌بینی ستونی و info ضریب‌ها، سیگمای "
            "مانده، بازهٔ پیش‌بینی ۹۵٪ از وزن‌های psi و سنجه‌های "
            "پس‌آزمایی را می‌دهد.\n"
            "مثال: [fc, info] = renewableforecast(50 + 20 * "
            "sin(2 * pi * (1:96) / 24), 6, 0, 100)",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
