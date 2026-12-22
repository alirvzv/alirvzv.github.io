"""Phase 790: binary choice -- logit and probit with marginal effects.

[b, stats] = logit(X, y)   /   [b, stats] = probit(X, y)
    Maximum likelihood by Newton-Raphson with step halving (bounded
    iterations); a constant is added.  stats: se/t/p from the
    observed information, loglik, fitted probabilities, average
    marginal effects of the slopes (margeff), and for logit the odds
    ratios.  Perfect separation is an error, never a silent huge b.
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

    def make(name, link):
        def fn(it, a):
            if len(a) != 2:
                raise EvalError(f"{name} دو ورودی می‌خواهد: "
                                f"[b, stats] = {name}(X, y)")
            X = mat(name, a[0])
            y = mat(name, a[1])
            if min(y.shape) != 1:
                raise EvalError(f"{name}: y بردار پاسخ دودویی است")
            y = y.ravel()
            n = len(y)
            if X.shape[0] != n:
                raise EvalError(f"{name}: شمار سطرهای X و y برابر نیست")
            if not np.all((y == 0) | (y == 1)):
                raise EvalError(f"{name}: y فقط صفر و یک می‌گیرد")
            if y.sum() == 0 or y.sum() == n:
                raise EvalError(f"{name}: y هر دو مقدار صفر و یک را "
                                "می‌خواهد")
            D = np.column_stack([np.ones(n), X])
            k = D.shape[1]
            if n <= k:
                raise EvalError(f"{name}: مشاهده کم است")
            if np.linalg.matrix_rank(D) < k:
                raise EvalError(f"{name}: ستون‌های X وابستهٔ خطی‌اند")
            from scipy import stats as _st

            def cdf_pdf(eta):
                if link == "logit":
                    p = 1 / (1 + np.exp(-np.clip(eta, -500, 500)))
                    return p, p * (1 - p)
                return _st.norm.cdf(eta), _st.norm.pdf(eta)

            def loglik(b):
                eta = D @ b
                if link == "logit":
                    return float(np.sum(y * eta
                                        - np.logaddexp(0, eta)))
                p, _ = cdf_pdf(eta)
                p = np.clip(p, 1e-300, 1 - 1e-16)
                return float(np.sum(y * np.log(p)
                                    + (1 - y) * np.log(1 - p)))

            b = np.zeros(k)
            ll = loglik(b)
            converged = False
            for _ in range(100):
                eta = D @ b
                p, f = cdf_pdf(eta)
                if link == "logit":
                    score_w = y - p
                    w = np.maximum(f, 1e-300)
                else:
                    denom = np.maximum(p * (1 - p), 1e-300)
                    score_w = (y - p) * f / denom
                    w = np.maximum(f ** 2 / denom, 1e-300)
                grad = D.T @ score_w
                hess = (D * w[:, None]).T @ D
                try:
                    step = np.linalg.solve(hess, grad)
                except np.linalg.LinAlgError:
                    raise EvalError(f"{name}: ماتریس اطلاعات تکین است") \
                        from None
                scale = 1.0
                for _h in range(50):
                    b_new = b + scale * step
                    ll_new = loglik(b_new)
                    if ll_new >= ll - 1e-12:
                        break
                    scale /= 2
                delta = np.max(np.abs(b_new - b))
                b, ll = b_new, ll_new
                if np.max(np.abs(b)) > 50:
                    raise EvalError(
                        f"{name}: جدایی کامل داده‌ها؛ ضرایب به "
                        "بی‌نهایت می‌روند و برآورد متناهی وجود ندارد")
                if delta < 1e-11:
                    converged = True
                    break
            if not converged:
                raise EvalError(f"{name}: نیوتن همگرا نشد")
            eta = D @ b
            p, f = cdf_pdf(eta)
            if link == "logit":
                w = np.maximum(f, 1e-300)
            else:
                w = np.maximum(f ** 2
                               / np.maximum(p * (1 - p), 1e-300), 1e-300)
            info = (D * w[:, None]).T @ D
            covb = np.linalg.inv(info)
            se = np.sqrt(np.maximum(np.diag(covb), 0))
            with np.errstate(divide="ignore", invalid="ignore"):
                tstat = np.where(se > 0,
                                 b / np.where(se > 0, se, 1), np.inf)
            pval = 2 * _st.norm.sf(np.abs(tstat))
            margeff = np.mean(f) * b[1:]
            fields = ["se", "t", "p", "covb", "loglik", "margeff",
                      "fitted", "nobs"]
            vals = {"se": se.reshape(-1, 1), "t": tstat.reshape(-1, 1),
                    "p": pval.reshape(-1, 1), "covb": covb,
                    "loglik": np.array([[ll]]),
                    "margeff": margeff.reshape(-1, 1),
                    "fitted": p.reshape(-1, 1),
                    "nobs": np.array([[float(n)]])}
            if link == "logit":
                fields.append("odds")
                vals["odds"] = np.exp(b).reshape(-1, 1)
            stats = StructArray(fields, [[vals]])
            return multi_out(it, [b.reshape(-1, 1), stats])
        return fn

    logit = make("logit", "logit")
    probit = make("probit", "probit")
    return {
        "logit": (logit,
                  "[b, stats] = logit(X, y)\n"
                  "رگرسیون لاجیت برای پاسخ دودویی: ثابت افزوده "
                  "می‌شود و برآورد بیشینهٔ درست‌نمایی با نیوتن است. "
                  "stats خطای معیار و p و لگاریتم درست‌نمایی و اثر "
                  "نهایی میانگین هر شیب (margeff، میانگین p(1-p) در "
                  "ضریب) و نسبت شانس‌ها (odds) و احتمال‌های برازش‌شده "
                  "را دارد؛ جدایی کامل داده‌ها خطاست، نه ضریب بزرگ "
                  "خاموش.\n"
                  "مثال: [b, stats] = logit(sin((1:60)'), "
                  "double(sin((1:60)') + 0.3*cos((1:60)') > 0))",
                  (2, 2), "مالی و اقتصادسنجی"),
        "probit": (probit,
                   "[b, stats] = probit(X, y)\n"
                   "رگرسیون پروبیت برای پاسخ دودویی: ثابت افزوده "
                   "می‌شود و برآورد بیشینهٔ درست‌نمایی با نیوتن است. "
                   "stats خطای معیار و p و لگاریتم درست‌نمایی و اثر "
                   "نهایی میانگین هر شیب (margeff، میانگین چگالی نرمال "
                   "در شاخص در ضریب) و احتمال‌های برازش‌شده را دارد؛ "
                   "جدایی کامل داده‌ها خطاست، نه ضریب بزرگ خاموش.\n"
                   "مثال: [b, stats] = probit(sin((1:60)'), "
                   "double(sin((1:60)') + 0.3*cos((1:60)') > 0))",
                   (2, 2), "مالی و اقتصادسنجی"),
    }
