"""Phase 509: censored Weibull MLE (weibullfit).

Two-parameter Weibull fitted by maximum likelihood under right
censoring.  Profiling out eta leaves a one-dimensional score
equation in beta, solved by bisection on log(beta); standard errors
come from the observed Fisher information in (log beta, log eta).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"weibullfit: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a) or a.ndim != 2 or min(a.shape) != 1 \
                or a.size == 0:
            raise EvalError(f"weibullfit: {what} باید بردار ناتهی حقیقی باشد")
        a = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(a)):
            raise EvalError(f"weibullfit: {what} نباید NaN یا Inf داشته باشد")
        return a

    def weibullfit(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "weibullfit یک یا دو ورودی می‌خواهد: "
                "[beta, eta, summary] = weibullfit(times, failed)")
        t = _vec(a[0], "times (زمان‌های مشاهده)")
        if np.any(t <= 0):
            raise EvalError("weibullfit: همهٔ زمان‌ها باید مثبت باشند")
        failed = np.ones(t.size)
        if len(a) == 2:
            failed = _vec(a[1], "failed (1 خرابی، 0 سانسور راست)")
            if failed.size != t.size \
                    or np.any((failed != 0) & (failed != 1)):
                raise EvalError(
                    "weibullfit: failed بردار 0 و 1 هم‌اندازهٔ times "
                    "است")
        r = float(failed.sum())
        if r < 2:
            raise EvalError(
                "weibullfit: دست‌کم دو خرابی لازم است؛ با کمتر از آن "
                "شکل وایبول شناسایی نمی‌شود")
        log_t = np.log(t)
        mean_fail_log = float(np.sum(failed * log_t) / r)

        def score(log_beta):
            beta = math.exp(log_beta)
            # Weights t^beta in log space for stability.
            lw = beta * log_t
            lw = lw - lw.max()
            w = np.exp(lw)
            return 1.0 / beta + mean_fail_log \
                - float(np.sum(w * log_t) / np.sum(w))

        lo, hi = -12.0, 12.0
        if score(lo) <= 0 or score(hi) >= 0:
            raise EvalError(
                "weibullfit: برآورد شکل متناهی نیست؛ زمان‌های خرابی "
                "پراکندگی کافی ندارند")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if score(mid) > 0:
                lo = mid
            else:
                hi = mid
        beta = math.exp(0.5 * (lo + hi))
        eta = float((np.sum(t ** beta) / r) ** (1.0 / beta))

        def loglik(log_beta, log_eta):
            b = math.exp(log_beta)
            return (r * log_beta - r * b * log_eta
                    + (b - 1.0) * float(np.sum(failed * log_t))
                    - float(np.sum(np.exp(b * (log_t - log_eta)))))

        ll = loglik(math.log(beta), math.log(eta))
        # Observed Fisher information by central differences.
        theta = np.array([math.log(beta), math.log(eta)])
        steps = np.array([1e-5, 1e-5])
        hess = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                ei = np.zeros(2)
                ej = np.zeros(2)
                ei[i] = steps[i]
                ej[j] = steps[j]
                hess[i, j] = (loglik(*(theta + ei + ej))
                              - loglik(*(theta + ei - ej))
                              - loglik(*(theta - ei + ej))
                              + loglik(*(theta - ei - ej))) \
                    / (4.0 * steps[i] * steps[j])
        try:
            cov = np.linalg.inv(-hess)
        except np.linalg.LinAlgError:
            raise EvalError(
                "weibullfit: ماتریس اطلاعات وارون‌پذیر نیست") from None
        if np.any(np.diag(cov) < 0):
            raise EvalError("weibullfit: ماتریس اطلاعات معین مثبت نیست")
        se_log = np.sqrt(np.diag(cov))
        z = 1.959963984540054
        ci_beta = beta * np.exp(np.array([-z, z]) * se_log[0])
        ci_eta = eta * np.exp(np.array([-z, z]) * se_log[1])
        fields = ["logLik", "seBeta", "seEta", "ciBeta", "ciEta", "B10",
                  "median", "mean", "failures", "censored", "aic"]
        summary = H["StructArray"](fields, [[{
            "logLik": np.array([[ll]]),
            "seBeta": np.array([[beta * se_log[0]]]),
            "seEta": np.array([[eta * se_log[1]]]),
            "ciBeta": ci_beta.reshape(1, -1),
            "ciEta": ci_eta.reshape(1, -1),
            "B10": np.array([[eta * (-math.log(0.9)) ** (1.0 / beta)]]),
            "median": np.array([[eta * math.log(2.0) ** (1.0 / beta)]]),
            "mean": np.array([[eta * math.gamma(1.0 + 1.0 / beta)]]),
            "failures": np.array([[r]]),
            "censored": np.array([[float(t.size - r)]]),
            "aic": np.array([[4.0 - 2.0 * ll]]),
        }]])
        return H["multi_out"](it, [np.array([[beta]]), np.array([[eta]]),
                                   summary])

    help_text = (
        "[beta, eta, summary] = weibullfit(times, failed)\n"
        "برازش درست‌نمایی بیشینهٔ وایبول دوبارامتری با سانسور راست: "
        "failed برابر 1 برای خرابی و 0 برای سانسور است (حذف آن یعنی "
        "همه خراب شده‌اند). eta پروفایل می‌شود و معادلهٔ امتیاز beta "
        "با دوبخشی روی log(beta) حل می‌شود؛ خطای معیار از اطلاعات "
        "فیشر مشاهده‌شده در مقیاس لگاریتمی است. summary لگاریتم "
        "درست‌نمایی، خطاهای معیار، فاصله‌های اطمینان 95 درصد، عمر "
        "B10 و میانه و میانگین و شمار خرابی و سانسور را دارد.\n"
        "مثال: [b, e, s] = weibullfit([120 340 560 900], [1 1 0 1])")
    return {"weibullfit": (weibullfit, help_text, (-1, 3),
                           "جعبه‌ابزار مهندسی صنایع")}
