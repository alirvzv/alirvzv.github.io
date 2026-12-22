"""Phase 369: tangency, minimum-variance and risk-parity portfolios.

portopt exists (244); this adds maxsharpe (tangency portfolio),
minvar (global minimum variance) and riskparity (equal risk
contributions). Long-only, fully invested; solved with SLSQP and
analytic gradients (scipy), risk parity via the log-barrier form.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def sigma(a, name):
        try:
            S = np.asarray(H["as_array"](a), dtype=float)
        except Exception:
            raise EvalError(f"{name}: Sigma باید ماتریس عددی باشد") \
                from None
        if S.ndim != 2 or S.shape[0] != S.shape[1] or S.shape[0] < 2:
            raise EvalError(f"{name}: Sigma ماتریس مربعی دست‌کم 2x2 است")
        if not np.all(np.isfinite(S)):
            raise EvalError(f"{name}: Sigma نباید NaN یا Inf داشته باشد")
        if np.max(np.abs(S - S.T)) > 1e-8 * max(1.0, np.max(np.abs(S))):
            raise EvalError(f"{name}: Sigma باید متقارن باشد")
        S = 0.5 * (S + S.T)
        if np.min(np.linalg.eigvalsh(S)) < -1e-10:
            raise EvalError(f"{name}: Sigma باید نیمه‌معین مثبت باشد")
        if np.any(np.diag(S) <= 0):
            raise EvalError(f"{name}: واریانس هر دارایی مثبت است")
        return S

    def mu_vec(a, n, name):
        try:
            m = np.asarray(H["as_array"](a), dtype=float)
        except Exception:
            raise EvalError(f"{name}: mu باید بردار عددی باشد") from None
        if m.size != n or min(m.shape) != 1 or not np.all(np.isfinite(m)):
            raise EvalError(f"{name}: mu بردار {n} عضوی است")
        return m.ravel()

    def solve(obj, jac, n, name):
        from scipy.optimize import minimize
        best = None
        starts = [np.full(n, 1.0 / n)] + \
            [np.eye(n)[i] * 0.9 + 0.1 / n for i in range(n)]
        for x0 in starts:
            res = minimize(obj, x0, jac=jac, method="SLSQP",
                           bounds=[(0.0, 1.0)] * n,
                           constraints=[{"type": "eq",
                                         "fun": lambda w: w.sum() - 1,
                                         "jac": lambda w: np.ones(n)}],
                           options={"ftol": 1e-14, "maxiter": 500})
            if res.success and (best is None or res.fun < best.fun):
                best = res
        if best is None:
            raise EvalError(f"{name}: بهینه‌سازی همگرا نشد")
        w = np.clip(best.x, 0, None)
        return w / w.sum()

    def maxsharpe(it, a):
        if len(a) not in (2, 3):
            raise EvalError("maxsharpe دو یا سه ورودی می‌خواهد: "
                            "[w, ret, risk] = maxsharpe(mu, Sigma, rf)")
        S = sigma(a[1], "maxsharpe")
        mu = mu_vec(a[0], S.shape[0], "maxsharpe")
        rf = 0.0
        if len(a) == 3:
            try:
                rf = float(H["scalar"](a[2]))
            except EvalError:
                raise EvalError("maxsharpe: rf نرخ بدون ریسک اسکالر است") \
                    from None
        ex = mu - rf
        if np.max(ex) <= 0:
            raise EvalError("maxsharpe: هیچ دارایی بازده مازاد مثبت ندارد؛ "
                            "سبد مماس تعریف نشده است")

        def neg_sharpe(w):
            var = w @ S @ w
            return -(ex @ w) / np.sqrt(max(var, 1e-300))

        def jac(w):
            var = w @ S @ w
            sd = np.sqrt(max(var, 1e-300))
            return -(ex * sd - (ex @ w) * (S @ w) / sd) / var
        w = solve(neg_sharpe, jac, len(mu), "maxsharpe")
        return multi_out(it, [w.reshape(-1, 1),
                              np.array([[mu @ w]]),
                              np.array([[np.sqrt(w @ S @ w)]])])

    def minvar(it, a):
        if len(a) != 1:
            raise EvalError("minvar یک ورودی می‌خواهد: "
                            "[w, risk] = minvar(Sigma)")
        S = sigma(a[0], "minvar")
        w = solve(lambda w: w @ S @ w, lambda w: 2 * S @ w,
                  S.shape[0], "minvar")
        return multi_out(it, [w.reshape(-1, 1),
                              np.array([[np.sqrt(w @ S @ w)]])])

    def riskparity(it, a):
        if len(a) != 1:
            raise EvalError("riskparity یک ورودی می‌خواهد: "
                            "[w, rc] = riskparity(Sigma)")
        S = sigma(a[0], "riskparity")
        n = S.shape[0]
        # minimise 0.5 w'Sw - (1/n) sum log w_i, then normalise:
        # at the optimum w_i (Sw)_i is equal for all i.
        from scipy.optimize import minimize
        res = minimize(lambda w: 0.5 * w @ S @ w
                       - np.sum(np.log(w)) / n,
                       np.full(n, 1.0 / n),
                       jac=lambda w: S @ w - 1.0 / (n * w),
                       method="L-BFGS-B",
                       bounds=[(1e-12, None)] * n,
                       options={"ftol": 1e-18, "maxiter": 1000})
        if not res.success:
            raise EvalError("riskparity: بهینه‌سازی همگرا نشد")
        w = res.x / res.x.sum()
        rc = w * (S @ w) / (w @ S @ w)  # fraction of total variance
        return multi_out(it, [w.reshape(-1, 1), rc.reshape(-1, 1)])

    cat = "مالی و اقتصادسنجی"
    note = " وزن‌ها نامنفی و مجموعشان یک است (فروش استقراضی نیست)."
    return {
        "maxsharpe": (maxsharpe,
                      "[w, ret, risk] = maxsharpe(mu, Sigma, rf)\n"
                      "سبد مماس مارکویتز: بیشینهٔ نسبت شارپ (mu-rf)/risk؛ "
                      "rf پیش‌فرض صفر." + note + "\n"
                      "مثال: [w, r, s] = maxsharpe([0.1;0.2], diag([0.04 0.09]))",
                      (-1, 3), cat),
        "minvar": (minvar,
                   "[w, risk] = minvar(Sigma)\n"
                   "سبد کمینه‌واریانس سراسری از ماتریس کوواریانس Sigma."
                   + note + "\n"
                   "مثال: [w, s] = minvar(diag([0.04 0.09]))",
                   (-1, 2), cat),
        "riskparity": (riskparity,
                       "[w, rc] = riskparity(Sigma)\n"
                       "سبد برابری ریسک: سهم هر دارایی از واریانس سبد "
                       "(rc) برابر است." + note + "\n"
                       "مثال: [w, rc] = riskparity(diag([0.04 0.09]))",
                       (-1, 2), cat),
    }
