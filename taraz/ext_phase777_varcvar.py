"""Phase 777: varcvar -- VaR/CVaR by four methods.

riskvar gives historical and normal VaR/CVaR; varcvar adds the
Cornish-Fisher expansion (skewness/kurtosis-corrected quantile,
CVaR by numerical integration of the corrected quantile function)
and a Student-t parametric model whose degrees of freedom come
from the excess kurtosis (df = 4 + 6/excessKurtosis, capped).
Losses are positive numbers; an optional horizon scales the mean
linearly and the deviation by sqrt(horizon).
"""
import math
from statistics import NormalDist

_NORM = NormalDist()


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def varcvar(it, a):
        if not 1 <= len(a) <= 3:
            raise EvalError(
                "varcvar یک تا سه ورودی می‌خواهد: [var, cvar, info] "
                "= varcvar(returns, alpha, horizon)")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "varcvar: returns بردار بازده‌های اعشاری است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError("varcvar: returns بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError("varcvar: returns متناهی است")
        returns = arr.ravel()
        if len(returns) < 20:
            raise EvalError(
                "varcvar: دست‌کم ۲۰ بازده لازم است تا چولگی و "
                "کشیدگی معنا داشته باشد")
        alpha, horizon = 0.95, 1.0
        for i, v in enumerate(a[1:]):
            try:
                x = float(H["scalar"](v))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "varcvar: alpha و horizon اسکالر عددی‌اند") \
                    from None
            if i == 0:
                alpha = x
            else:
                horizon = x
        if not 0.5 < alpha < 1.0:
            raise EvalError(
                "varcvar: alpha سطح اطمینان میان ۰٫۵ و ۱ است")
        if horizon <= 0 or not math.isfinite(horizon):
            raise EvalError("varcvar: horizon مثبت است")
        losses = -returns
        mu = float(losses.mean())
        sigma = float(losses.std(ddof=1))
        if sigma == 0.0:
            raise EvalError("varcvar: بازده‌ها ثابت‌اند؛ ریسکی نیست")
        centred = losses - mu
        m2 = float((centred ** 2).mean())
        skew = float((centred ** 3).mean() / m2 ** 1.5)
        exkurt = float((centred ** 4).mean() / m2 ** 2 - 3.0)
        # Historical.
        hist_var = float(np.quantile(losses, alpha, method="linear"))
        tail = losses[losses >= hist_var]
        hist_cvar = float(tail.mean()) if tail.size \
            else float(losses.max())
        # Normal.
        z = _NORM.inv_cdf(alpha)
        norm_var = mu + sigma * z
        norm_cvar = mu + sigma * _NORM.pdf(z) / (1.0 - alpha)
        # Cornish-Fisher on the loss distribution.
        def cf_quantile(prob):
            zz = _NORM.inv_cdf(prob)
            return mu + sigma * (
                zz + (zz ** 2 - 1.0) * skew / 6.0
                + (zz ** 3 - 3.0 * zz) * exkurt / 24.0
                - (2.0 * zz ** 3 - 5.0 * zz) * skew ** 2 / 36.0)

        cf_var = cf_quantile(alpha)
        grid = np.linspace(alpha, 1.0 - 1e-10, 2001)
        cf_cvar = float(np.trapz(
            [cf_quantile(float(p)) for p in grid], grid)
            / (1.0 - alpha))
        # Student-t, df from excess kurtosis.
        from scipy import stats as _stats
        if exkurt > 0.05:
            df = min(4.0 + 6.0 / exkurt, 100.0)
        else:
            df = 100.0
        scale = sigma * math.sqrt((df - 2.0) / df)
        t_q = float(_stats.t.ppf(alpha, df))
        t_var = mu + scale * t_q
        t_cvar = mu + scale * float(_stats.t.pdf(t_q, df)) \
            / (1.0 - alpha) * (df + t_q ** 2) / (df - 1.0)
        var = np.array([hist_var, norm_var, cf_var, t_var])
        cvar = np.array([hist_cvar, norm_cvar, cf_cvar, t_cvar])
        # Horizon: mean scales linearly, deviation by sqrt(h).
        var = horizon * mu + math.sqrt(horizon) * (var - mu)
        cvar = horizon * mu + math.sqrt(horizon) * (cvar - mu)
        fields = ["alpha", "horizon", "meanLoss", "stdLoss",
                  "skewness", "excessKurtosis", "studentDf",
                  "numObs", "methods"]
        row = {
            "alpha": num(alpha), "horizon": num(horizon),
            "meanLoss": num(mu), "stdLoss": num(sigma),
            "skewness": num(skew), "excessKurtosis": num(exkurt),
            "studentDf": num(df), "numObs": num(len(returns)),
            "methods": "historical normal cornishFisher studentT",
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [var.reshape(1, -1),
                              cvar.reshape(1, -1), info])

    return {
        "varcvar": (
            varcvar,
            "[var, cvar, info] = varcvar(returns, alpha, horizon)\n"
            "ارزش در معرض خطر و میانگین زیان فراتر از آن با چهار "
            "روش در سطح اطمینان alpha (پیش‌فرض ۰٫۹۵): تاریخی، "
            "نرمال، کورنیش–فیشر با تصحیح چولگی و کشیدگی (CVaR آن "
            "از انتگرال عددی تابع چندک تصحیح‌شده) و تیِ استیودنت "
            "پارامتری با درجهٔ آزادی از کشیدگی مازاد "
            "df = 4 + 6/excessKurtosis. ستون‌های var و cvar به "
            "همین ترتیب‌اند و زیان عدد مثبت است. horizon اختیاری "
            "میانگین را خطی و انحراف را با sqrt(horizon) مقیاس "
            "می‌کند. info گشتاورهای توزیع زیان و df را می‌دهد.\n"
            "مثال: [var, cvar, info] = varcvar([0.01 -0.02 0.005 "
            "-0.03 0.012 -0.008 0.02 -0.015 0.004 -0.025 0.009 "
            "-0.011 0.017 -0.006 0.003 -0.04 0.014 -0.019 0.007 "
            "-0.013], 0.95)",
            (-1, 3), "مالی و اقتصادسنجی"),
    }
