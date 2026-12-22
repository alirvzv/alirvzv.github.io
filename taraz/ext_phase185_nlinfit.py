"""Phase 185: nonlinear least squares with parameter CIs.

[beta, R, J, CovB, MSE] = nlinfit(X, y, modelfun, beta0)
    modelfun(beta, X) predicts y; beta0 is the starting vector. Solved
    by a trust-region reflective least-squares (scipy) with a central
    finite-difference Jacobian J of the model at the solution.
    R = y - modelfun(beta, X), MSE = sum(R.^2)/(n-p),
    CovB = MSE * inv(J'J).
ci = nlparci(beta, R, 'covar', CovB[, 'alpha', alpha])
ci = nlparci(beta, R, 'jacobian', J[, 'alpha', alpha])
    Wald confidence intervals beta +/- t(1-alpha/2, n-p) * se.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def vec(name, v, what):
        a = mat(name, v)
        if min(a.shape) != 1:
            raise EvalError(f"{name}: {what} بردار است")
        return a.ravel()

    # ---------------------------------------------------------- nlinfit
    def nlinfit(it, a):
        if len(a) != 4:
            raise EvalError("nlinfit چهار ورودی می‌خواهد: [beta, R, J, "
                            "CovB, MSE] = nlinfit(X, y, modelfun, beta0)")
        X = mat("nlinfit", a[0])
        y = vec("nlinfit", a[1], "y")
        n = len(y)
        if X.shape[0] != n and not (X.shape[1] == n and X.shape[0] == 1):
            raise EvalError("nlinfit: شمار سطرهای X و طول y برابر نیست")
        beta0 = vec("nlinfit", a[3], "beta0")
        p = len(beta0)
        if n <= p:
            raise EvalError("nlinfit: مشاهده‌ها از پارامترها بیشتر باشند")
        fun = a[2]
        if isinstance(fun, str):
            call = lambda beta: it.call_named(
                fun, [beta.reshape(-1, 1), X], 1)
        elif hasattr(fun, "name") or type(fun).__name__ == "FunctionHandle":
            call = lambda beta: it.call_handle(
                fun, [beta.reshape(-1, 1), X], 1)
        else:
            raise EvalError("nlinfit: modelfun دستگیرهٔ تابع است، مثل "
                            "@(beta, X) beta(1)*exp(beta(2)*X)")

        def model(beta):
            out = call(np.asarray(beta, dtype=float))
            arr = mat("nlinfit", out)
            if arr.size != n:
                raise EvalError("nlinfit: خروجی modelfun باید به طول y باشد "
                                f"({n} مقدار، نه {arr.size})")
            return arr.ravel()

        model(beta0)            # surface model errors before optimising
        from scipy.optimize import least_squares
        try:
            sol = least_squares(lambda b: model(b) - y, beta0,
                                method="lm", xtol=1e-12, ftol=1e-12)
        except EvalError:
            raise
        except Exception:
            raise EvalError("nlinfit: بهینه‌سازی همگرا نشد؛ beta0 نزدیک‌تر "
                            "به جواب بده")
        beta = sol.x
        R = y - model(beta)
        # central-difference Jacobian of the model at beta
        J = np.empty((n, p))
        for j in range(p):
            h = 1e-6 * max(1.0, abs(beta[j]))
            bp = beta.copy(); bp[j] += h
            bm = beta.copy(); bm[j] -= h
            J[:, j] = (model(bp) - model(bm)) / (2 * h)
        if np.linalg.matrix_rank(J) < p:
            raise EvalError("nlinfit: ژاکوبین مدل در جواب کم‌رتبه است؛ "
                            "پارامترها شناسایی‌پذیر نیستند")
        mse = float(R @ R) / (n - p)
        covb = mse * np.linalg.inv(J.T @ J)
        return multi_out(it, [beta.reshape(-1, 1), R.reshape(-1, 1), J,
                              covb, np.array([[mse]])])

    # ---------------------------------------------------------- nlparci
    def nlparci(it, a):
        if len(a) < 3:
            raise EvalError("nlparci سه ورودی می‌خواهد: ci = nlparci(beta, "
                            "R, 'covar', CovB) یا nlparci(beta, R, "
                            "'jacobian', J)")
        beta = vec("nlparci", a[0], "beta")
        R = vec("nlparci", a[1], "R")
        n, p = len(R), len(beta)
        if n <= p:
            raise EvalError("nlparci: درجهٔ آزادی n-p باید مثبت باشد")
        rest = list(a[2:])
        covb = None
        # legacy positional Jacobian: nlparci(beta, R, J)
        if rest and H["text_of"](rest[0]) is None:
            J = mat("nlparci", rest[0])
            rest = rest[1:]
            covb = _covb_from_jac(J, R, n, p)
        opts = H["name_value"]("nlparci", rest,
                               ["covar", "jacobian", "alpha"])
        if "covar" in opts:
            covb = mat("nlparci", opts["covar"])
            if covb.shape != (p, p):
                raise EvalError(f"nlparci: CovB باید {p}x{p} باشد")
        if "jacobian" in opts:
            J = mat("nlparci", opts["jacobian"])
            covb = _covb_from_jac(J, R, n, p)
        if covb is None:
            raise EvalError("nlparci: یا 'covar' و CovB بده یا "
                            "'jacobian' و J")
        alpha = 0.05
        if "alpha" in opts:
            alpha = float(H["scalar"](opts["alpha"]))
            if not 0 < alpha < 1:
                raise EvalError("nlparci: alpha میان 0 و 1 است")
        diag = np.diag(covb)
        if np.any(diag < 0):
            raise EvalError("nlparci: قطر CovB نباید منفی باشد")
        from scipy import stats as _st
        tcrit = _st.t.ppf(1 - alpha / 2, n - p)
        half = tcrit * np.sqrt(diag)
        return np.column_stack([beta - half, beta + half])

    def _covb_from_jac(J, R, n, p):
        if J.shape != (n, p):
            raise EvalError(f"nlparci: J باید {n}x{p} باشد")
        if np.linalg.matrix_rank(J) < p:
            raise EvalError("nlparci: J کم‌رتبه است")
        mse = float(R @ R) / (n - p)
        return mse * np.linalg.inv(J.T @ J)

    cat = "آمار و احتمال"
    return {
        "nlinfit": (nlinfit,
                    "[beta, R, J, CovB, MSE] = nlinfit(X, y, modelfun, beta0)\n"
                    "برازش کمترین مربعات غیرخطی مدل modelfun(beta, X) بر y "
                    "از نقطهٔ آغاز beta0؛ R باقیمانده، J ژاکوبین مدل در "
                    "جواب، CovB = MSE*inv(J'J) کوواریانس پارامترها و MSE "
                    "میانگین مربع خطاست.\n"
                    "مثال: [beta, R] = nlinfit((0:5)', 2*exp(0.5*(0:5)'), @(b, X) b(1)*exp(b(2)*X), [1; 0])",
                    (4, 5), cat),
        "nlparci": (nlparci,
                    "ci = nlparci(beta, R, 'covar', CovB, 'alpha', alpha)\n"
                    "بازهٔ اطمینان پارامترهای مدل غیرخطی: beta به‌علاوه/منهای "
                    "t(1-alpha/2, n-p) برابر خطای معیار؛ به جای CovB می‌توان "
                    "'jacobian' و J داد. alpha پیش‌فرض 0.05 است.\n"
                    "مثال: ci = nlparci([2; 0.5], [0.1; -0.2; 0.05; -0.1; 0.15; -0.05], 'covar', [0.04 0; 0 0.01])",
                    (7, 1), cat),
    }
