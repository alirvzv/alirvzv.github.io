"""Phase 240: Value-at-Risk and CVaR, historical and normal."""

from statistics import NormalDist

_NORM = NormalDist()


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"riskvar: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"riskvar: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0:
            raise EvalError(f"riskvar: {what} باید بردار ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"riskvar: {what} نباید NaN یا Inf داشته باشد")
        return a.ravel()

    def riskvar(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "riskvar یک یا دو ورودی می‌خواهد: riskvar(returns) یا "
                "riskvar(returns, alpha)")
        returns = _vec(a[0], "returns (بازده‌های دوره‌ای، مثل ‎-0.02)")
        if returns.size < 5:
            raise EvalError(
                "riskvar: دست‌کم 5 بازده لازم است تا چندک تاریخی معنا "
                "داشته باشد")
        alphas = np.array([0.95])
        if len(a) == 2:
            alphas = _vec(a[1], "alpha (سطح اطمینان)")
            if np.any((alphas <= 0.5) | (alphas >= 1)):
                raise EvalError(
                    "riskvar: alpha سطح اطمینان میان 0.5 و 1 است، "
                    "مثل 0.95 یا 0.99")
        losses = -returns
        mu = float(returns.mean())
        sigma = float(returns.std(ddof=1))
        rows = []
        for alpha in alphas:
            # Historical: linear-interpolated loss quantile; CVaR is
            # the mean of losses at or beyond it (never empty: the
            # maximum loss always qualifies).
            hist_var = float(np.quantile(losses, alpha, method="linear"))
            tail = losses[losses >= hist_var]
            hist_cvar = float(tail.mean()) if tail.size else float(
                losses.max())
            exceed = float(np.sum(losses > hist_var))
            # Normal (variance-covariance): loss ~ N(-mu, sigma^2).
            z = _NORM.inv_cdf(alpha)
            norm_var = -mu + sigma * z
            norm_cvar = -mu + sigma * _NORM.pdf(z) / (1.0 - alpha)
            rows.append([alpha, hist_var, hist_cvar, norm_var,
                         norm_cvar, exceed])
        table = np.array(rows, dtype=float)
        fields = ["mu", "sigma", "numObs", "maxLoss", "minReturn",
                  "alphas"]
        summary = H["StructArray"](fields, [[{
            "mu": np.array([[mu]]),
            "sigma": np.array([[sigma]]),
            "numObs": np.array([[float(returns.size)]]),
            "maxLoss": np.array([[float(losses.max())]]),
            "minReturn": np.array([[float(returns.min())]]),
            "alphas": alphas.reshape(1, -1),
        }]])
        return H["multi_out"](it, [table, summary])

    help_text = (
        "[table, summary] = riskvar(returns)  یا  "
        "riskvar(returns, alpha)\n"
        "ارزش در معرض خطر VaR و میانگین زیان فراتر از آن CVaR در سطح "
        "اطمینان alpha (پیش‌فرض 0.95، بردار هم می‌شود) از بازده‌های "
        "دوره‌ای returns به صورت اعشاری: زیان منفی بازده است. تاریخی با "
        "چندک درون‌یابی‌شدهٔ زیان‌ها و میانگین زیان‌های دست‌کم VaR؛ نرمال "
        "با میانگین و انحراف معیار نمونه، VaR = -mu + sigma*z و "
        "CVaR = -mu + sigma*phi(z)/(1-alpha). ستون‌های table به ازای هر "
        "alpha: [alpha، VaR تاریخی، CVaR تاریخی، VaR نرمال، CVaR "
        "نرمال، شمار گذر زیان از VaR تاریخی].\n"
        "مثال: [t, s] = riskvar([-0.10 -0.05 0 0.05 0.10], 0.8)")
    return {"riskvar": (riskvar, help_text, (-1, 2),
                        "جعبه‌ابزار مهندسی صنایع")}
