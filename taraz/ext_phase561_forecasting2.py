"""Phase 561: demandforecast -- demand forecasting with model selection.

Candidate models: naive, seasonal naive, simple exponential smoothing,
Holt trend, additive Holt-Winters, Croston/SBA for intermittent demand
and linear trend.  Smoothing constants are grid-searched on one-step
SSE; the model itself is chosen by rolling-origin (expanding window)
cross-validation RMSE over the last origins, which is a stronger and
more honest selector than in-sample fit alone.  Prediction intervals
use the chosen model's one-step residual sigma scaled by sqrt(step).
This complements forecastsel (no seasonality / intermittency there).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "جعبه‌ابزار مهندسی صنایع"
    GRID = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98]

    def vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"demandforecast: {what} باید بردار عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"demandforecast: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0:
            raise EvalError(f"demandforecast: {what} باید بردار ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"demandforecast: {what} نباید NaN یا Inf داشته باشد")
        return a.ravel()

    # Each fitter returns (forecast(h), one-step residuals) or None when
    # the training window is too short for that model.
    def fit_naive(y, h, m):
        return np.full(h, y[-1]), np.diff(y)

    def fit_snaive(y, h, m):
        if m < 2 or y.size < m:
            return None
        fc = np.array([y[y.size - m + (k % m)] for k in range(h)])
        return fc, y[m:] - y[:-m]

    def fit_ses(y, h, m):
        best = None
        for al in GRID:
            lev = y[0]
            res = []
            for t in range(1, y.size):
                res.append(y[t] - lev)
                lev = al * y[t] + (1 - al) * lev
            sse = float(np.dot(res, res))
            if best is None or sse < best[0]:
                best = (sse, lev, np.array(res), al)
        _, lev, res, _ = best
        return np.full(h, lev), res

    def fit_holt(y, h, m):
        if y.size < 3:
            return None
        best = None
        for al in GRID:
            for be in GRID:
                lev, tr = y[0], y[1] - y[0]
                res = []
                for t in range(1, y.size):
                    res.append(y[t] - (lev + tr))
                    new = al * y[t] + (1 - al) * (lev + tr)
                    tr = be * (new - lev) + (1 - be) * tr
                    lev = new
                sse = float(np.dot(res, res))
                if best is None or sse < best[0]:
                    best = (sse, lev, tr, np.array(res))
        _, lev, tr, res = best
        return lev + tr * np.arange(1, h + 1), res

    def fit_hw(y, h, m):
        if m < 2 or y.size < 2 * m:
            return None
        best = None
        for al in GRID:
            for be in GRID:
                for ga in GRID:
                    lev = float(np.mean(y[:m]))
                    tr = float((np.mean(y[m:2 * m]) - lev) / m)
                    sea = [y[i] - lev for i in range(m)]
                    res = []
                    for t in range(m, y.size):
                        s = sea[t % m]
                        res.append(y[t] - (lev + tr + s))
                        new = al * (y[t] - s) + (1 - al) * (lev + tr)
                        sea[t % m] = ga * (y[t] - new) + (1 - ga) * s
                        tr = be * (new - lev) + (1 - be) * tr
                        lev = new
                    sse = float(np.dot(res, res))
                    if best is None or sse < best[0]:
                        best = (sse, lev, tr, list(sea), np.array(res))
        _, lev, tr, sea, res = best
        fc = np.array([lev + tr * (k + 1) + sea[(y.size + k) % m]
                       for k in range(h)])
        return fc, res

    def fit_croston(y, h, m):
        nz = np.flatnonzero(y > 0)
        if nz.size < 2:
            return None
        best = None
        for al in GRID:
            z = y[nz[0]]
            p = float(nz[0] + 1)
            last = nz[0]
            res = []
            rate = (1 - al / 2) * z / p      # SBA correction
            for t in range(nz[0] + 1, y.size):
                res.append(y[t] - rate)
                if y[t] > 0:
                    z = al * y[t] + (1 - al) * z
                    p = al * (t - last) + (1 - al) * p
                    last = t
                    rate = (1 - al / 2) * z / p
            sse = float(np.dot(res, res)) if res else 0.0
            if best is None or sse < best[0]:
                best = (sse, rate, np.array(res))
        _, rate, res = best
        return np.full(h, rate), res

    def fit_trend(y, h, m):
        t = np.arange(1, y.size + 1, dtype=float)
        A = np.column_stack([np.ones_like(t), t])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        fc = coef[0] + coef[1] * np.arange(y.size + 1, y.size + h + 1)
        return fc, res

    MODELS = [("naive", fit_naive), ("seasonalNaive", fit_snaive),
              ("ses", fit_ses), ("holt", fit_holt),
              ("holtWinters", fit_hw), ("crostonSBA", fit_croston),
              ("linearTrend", fit_trend)]

    def demandforecast(it, a):
        if len(a) < 1:
            raise EvalError("demandforecast: demandforecast(y, horizon, "
                            "'Season', m)")
        y = vec(a[0], "y (سری تقاضا)")
        if np.any(y < 0):
            raise EvalError("demandforecast: تقاضا نمی‌تواند منفی باشد")
        if y.size < 8:
            raise EvalError("demandforecast: دست‌کم 8 مشاهده لازم است تا "
                            "اعتبارسنجی غلتان معنا داشته باشد")
        if y.size > 5000:
            raise EvalError("demandforecast: حداکثر 5000 مشاهده")
        horizon = 3
        rest = list(a[1:])
        if rest and not isinstance(rest[0], str):
            horizon = float(H["scalar"](rest[0]))
            rest = rest[1:]
        if horizon != int(horizon) or not 1 <= horizon <= 60:
            raise EvalError("demandforecast: horizon عدد صحیح میان 1 و 60 است")
        horizon = int(horizon)
        opts = H["name_value"]("demandforecast", rest,
                               ["Season", "Origins", "Level"])
        season = int(H["scalar"](opts["Season"])) if "Season" in opts else 1
        if season < 1 or season > 366:
            raise EvalError("demandforecast: Season عدد صحیح میان 1 و 366 است")
        origins = int(H["scalar"](opts["Origins"])) if "Origins" in opts else 8
        if not 1 <= origins <= 50:
            raise EvalError("demandforecast: Origins میان 1 و 50 است")
        level = float(H["scalar"](opts["Level"])) if "Level" in opts else 0.95
        if not 0.5 < level < 0.999:
            raise EvalError("demandforecast: Level میان 0.5 و 0.999 است")
        from scipy.stats import norm
        z = float(norm.ppf(0.5 + level / 2))

        n = y.size
        steps = min(horizon, 6)
        first_origin = max(6, n - origins)
        cv = np.full(len(MODELS), np.inf)
        for i, (_, fit) in enumerate(MODELS):
            errs = []
            for o in range(first_origin, n):
                got = fit(y[:o], steps, season)
                if got is None:
                    errs = None
                    break
                s = min(steps, n - o)
                errs.extend((y[o:o + s] - np.maximum(got[0][:s], 0.0)).tolist())
            if errs:
                cv[i] = float(np.sqrt(np.mean(np.square(errs))))
        if not np.any(np.isfinite(cv)):
            raise EvalError("demandforecast: هیچ مدلی بر این سری برازش نشد")
        # Earliest model wins near-ties (simpler model preferred).
        best = float(np.min(cv))
        chosen = int(np.flatnonzero(cv <= best + 1e-9 * (1 + best))[0])
        fc, res = MODELS[chosen][1](y, horizon, season)
        fc = np.maximum(np.asarray(fc, dtype=float), 0.0)
        sigma = float(np.std(res, ddof=1)) if res.size > 1 else 0.0
        half = z * sigma * np.sqrt(np.arange(1, horizon + 1))
        lower = np.maximum(fc - half, 0.0)
        upper = fc + half
        names = [nm for nm, _ in MODELS]
        fields = ["chosen", "chosenName", "modelNames", "cvRmse",
                  "sigma", "lower", "upper", "season", "horizon"]
        info = H["StructArray"](fields, [[{
            "chosen": np.array([[float(chosen + 1)]]),
            "chosenName": names[chosen],
            "modelNames": H["CellArray"]([names]),
            "cvRmse": cv.reshape(1, -1),
            "sigma": np.array([[sigma]]),
            "lower": lower.reshape(1, -1),
            "upper": upper.reshape(1, -1),
            "season": np.array([[float(season)]]),
            "horizon": np.array([[float(horizon)]]),
        }]])
        return H["multi_out"](it, [fc.reshape(1, -1), info])

    help_text = (
        "[fc, info] = demandforecast(y, horizon, 'Season', m, 'Origins', k, 'Level', 0.95)\n"
        "پیش‌بینی تقاضا با انتخاب مدل از میان نایو، نایو فصلی، هموارسازی نمایی ساده، هولت، "
        "هولت-وینترز جمعی، کراستون/SBA برای تقاضای متناوب و روند خطی: ثابت‌های هموارسازی با "
        "جست‌وجوی شبکه‌ای روی SSE یک‌گام و خود مدل با RMSE اعتبارسنجی غلتان (پنجرهٔ گسترش‌یابنده "
        "روی Origins مبدأ پایانی) برگزیده می‌شود؛ تساوی نزدیک به مدل ساده‌تر می‌رسد. fc پیش‌بینی "
        "horizon دورهٔ آینده (نامنفی) و info نام و شمارهٔ مدل برگزیده، cvRmse همهٔ مدل‌ها، "
        "سیگمای باقیمانده و بازهٔ پیش‌بینی lower/upper در سطح Level است. Season طول فصل "
        "(پیش‌فرض 1 یعنی بی‌فصل) و برای مدل‌های فصلی دست‌کم دو فصل داده می‌خواهد.\n"
        "مثال: [fc, info] = demandforecast(repmat([10 20 30 40], 1, 6), 4, 'Season', 4)")
    return {"demandforecast": (demandforecast, help_text, (-1, 2), CAT)}
