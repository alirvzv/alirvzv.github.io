"""Phase 508: M/G/1 with Pareto (heavy-tailed) service.

Exact Pollaczek-Khinchine mean when the service variance is finite
(alpha>2; infinite mean wait otherwise, reported as Inf), plus the
subexponential tail asymptotic P(Wq>x) ~ rho/(1-rho) * P(S_e>x)
with the exact equilibrium-residual tail of the Pareto law, so the
power-law exponent alpha-1 and its constant are both explicit.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"heavytailed: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"heavytailed: {what} باید ماتریس ناتهی حقیقی باشد")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"heavytailed: {what} نباید NaN یا Inf داشته باشد")
        return a

    def heavytailed(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "heavytailed سه یا چهار ورودی می‌خواهد: "
                "[tail, summary] = heavytailed(lambda, alpha, xm, x)")
        scalars = []
        for v, what in zip(a[:3], ("lambda (نرخ ورود)",
                                   "alpha (شکل پارتو)",
                                   "xm (کمینهٔ زمان خدمت)")):
            m = _mat(v, what)
            if m.size != 1:
                raise EvalError(f"heavytailed: {what} باید اسکالر باشد")
            scalars.append(float(m.ravel()[0]))
        lam, alpha, xm = scalars
        if lam <= 0 or xm <= 0:
            raise EvalError("heavytailed: lambda و xm باید مثبت باشند")
        if alpha <= 1.0:
            raise EvalError(
                "heavytailed: alpha باید از 1 بزرگ‌تر باشد وگرنه "
                "میانگین خدمت نامتناهی و صف همیشه ناپایدار است")
        mean_s = alpha * xm / (alpha - 1.0)
        rho = lam * mean_s
        if rho >= 1.0:
            raise EvalError(
                "heavytailed: صف ناپایدار است؛ lambda*E[S] باید از 1 "
                "کمتر باشد")
        if alpha > 2.0:
            mean_s2 = alpha * xm ** 2 / (alpha - 2.0)
            var_s = mean_s2 - mean_s ** 2
            mean_wq = lam * mean_s2 / (2.0 * (1.0 - rho))
            residual_mean = mean_s2 / (2.0 * mean_s)
        else:
            mean_s2 = var_s = mean_wq = residual_mean = math.inf
        x = np.array([xm * 10.0 ** k for k in range(5)])
        if len(a) == 4:
            xm_mat = _mat(a[3], "x (آستانه‌های دم)")
            if min(xm_mat.shape) != 1 or np.any(xm_mat <= 0):
                raise EvalError(
                    "heavytailed: x بردار آستانه‌های مثبت است")
            x = xm_mat.ravel()

        def residual_tail(t):
            # P(S_e>t) exact for Pareto service.
            if t >= xm:
                return (1.0 / alpha) * (xm / t) ** (alpha - 1.0)
            return 1.0 - t * (alpha - 1.0) / (alpha * xm)

        tail = np.array([min(1.0, rho / (1.0 - rho) * residual_tail(t))
                         for t in x])
        table = np.column_stack([x, tail])

        def quantile(q):
            # Solve rho/(1-rho) * (1/alpha)(xm/x)^(alpha-1) = q.
            return xm * (rho / ((1.0 - rho) * alpha * q)) \
                ** (1.0 / (alpha - 1.0))

        fields = ["rho", "meanService", "varService", "meanWq", "meanW",
                  "tailExponent", "residualMean", "quantile99",
                  "quantile999", "probWait"]
        vals = [rho, mean_s, var_s, mean_wq, mean_wq + mean_s,
                alpha - 1.0, residual_mean, quantile(0.01),
                quantile(0.001), rho]
        summary = H["StructArray"](
            fields, [[{f: np.array([[v]]) for f, v in zip(fields, vals)}]])
        return H["multi_out"](it, [table, summary])

    help_text = (
        "[table, summary] = heavytailed(lambda, alpha, xm, x)\n"
        "صف M/G/1 با خدمت پارتو دم‌سنگین P(S>t)=(xm/t)^alpha برای "
        "t>=xm. میانگین انتظار از پولاچک-خینچین دقیق است اگر "
        "alpha>2 و وگرنه نامتناهی گزارش می‌شود، و دم انتظار از "
        "مجازی زیرنمایی P(Wq>x) ~ rho/(1-rho)*P(S_e>x) با دم دقیق "
        "ماندهٔ تعادلی پارتو می‌آید؛ پس نمای دم alpha-1 و ثابت آن هر "
        "دو صریح‌اند و در x بزرگ معتبرند. table ستون‌های [x، دم "
        "تقریبی] برای آستانه‌های x (پیش‌فرض توان‌های ده برابر xm) و "
        "summary بهره‌برداری، گشتاورهای خدمت، میانگین انتظار و "
        "چندک‌های 99 و 99.9 درصد مجانبی را دارد.\n"
        "مثال: [t, s] = heavytailed(0.4, 2.5, 1, [10 100 1000])")
    return {"heavytailed": (heavytailed, help_text, (-1, 2),
                            "جعبه‌ابزار مهندسی صنایع")}
