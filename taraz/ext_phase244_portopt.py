"""Phase 244: Markowitz mean-variance portfolio optimization (long-only)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]

    def portopt(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "portopt دو یا سه ورودی می‌خواهد: "
                "portopt(mu, Sigma [, targetReturn])")
        mu_arr = as_array(a[0])
        sig_arr = as_array(a[1])
        if not isinstance(mu_arr, np.ndarray) or np.iscomplexobj(mu_arr) \
                or mu_arr.size == 0 or min(mu_arr.shape) != 1:
            raise EvalError("portopt: mu باید بردار بازده مورد انتظار باشد")
        mu = np.asarray(mu_arr, dtype=float).ravel()
        n = len(mu)
        if not isinstance(sig_arr, np.ndarray) or np.iscomplexobj(sig_arr) \
                or sig_arr.shape != (n, n):
            raise EvalError(
                "portopt: Sigma باید ماتریس کوواریانس مربعی هم‌بعد با mu باشد")
        sigma = np.asarray(sig_arr, dtype=float)
        if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(sigma))):
            raise EvalError("portopt: mu و Sigma نباید نامتناهی باشند")
        if np.max(np.abs(sigma - sigma.T)) > 1e-10 * max(1.0, np.max(np.abs(sigma))):
            raise EvalError("portopt: Sigma باید متقارن باشد")
        sigma = 0.5 * (sigma + sigma.T)
        eig = np.linalg.eigvalsh(sigma)
        if eig[0] < -1e-10 * max(1.0, eig[-1]):
            raise EvalError(
                "portopt: Sigma باید نیمه‌معین مثبت باشد؛ ماتریس کوواریانس نیست")
        target = None
        if len(a) == 3:
            t = as_array(a[2])
            if not isinstance(t, np.ndarray) or np.iscomplexobj(t) or t.size != 1:
                raise EvalError("portopt: targetReturn باید اسکالر باشد")
            target = float(np.asarray(t, dtype=float).ravel()[0])
            if not np.isfinite(target):
                raise EvalError("portopt: targetReturn نباید نامتناهی باشد")
            if target < mu.min() - 1e-12 or target > mu.max() + 1e-12:
                raise EvalError(
                    "portopt: بازده هدف بیرون از بازهٔ [min(mu), max(mu)] است "
                    "و با وزن‌های نامنفی دست‌یافتنی نیست")
            target = min(max(target, mu.min()), mu.max())

        from scipy.optimize import minimize
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0,
                 "jac": lambda w: np.ones(n)}]
        if target is not None:
            cons.append({"type": "eq",
                         "fun": lambda w: float(mu @ w) - target,
                         "jac": lambda w: mu})
        # Feasible start: equal weights, or the two-asset blend that
        # hits the target return exactly.
        if target is None:
            w0 = np.full(n, 1.0 / n)
        else:
            lo = int(np.argmin(mu)); hi = int(np.argmax(mu))
            w0 = np.zeros(n)
            if hi == lo:
                w0[:] = 1.0 / n
            else:
                frac = (target - mu[lo]) / (mu[hi] - mu[lo])
                w0[hi] = frac; w0[lo] = 1.0 - frac
        best = None
        starts = [w0] + [np.eye(n)[i] for i in range(n)] \
            if target is None else [w0]
        for s in starts:
            res = minimize(lambda w: float(w @ sigma @ w), s,
                           jac=lambda w: 2.0 * sigma @ w,
                           bounds=[(0.0, None)] * n, constraints=cons,
                           method="SLSQP",
                           options={"ftol": 1e-14, "maxiter": 1000})
            if res.success or (best is None and np.all(res.x >= -1e-8)):
                if best is None or res.fun < best.fun:
                    best = res
        if best is None:
            raise EvalError("portopt: بهینه‌سازی همگرا نشد؛ Sigma را بنگر")
        w = np.clip(best.x, 0.0, None)
        if w.sum() <= 0:
            raise EvalError("portopt: بهینه‌سازی همگرا نشد؛ Sigma را بنگر")
        w = w / w.sum()
        if target is not None and abs(float(mu @ w) - target) > 1e-6:
            raise EvalError("portopt: بازده هدف با دقت کافی دست‌یافتنی نشد")
        ret = float(mu @ w)
        var = float(w @ sigma @ w)
        risk = float(np.sqrt(max(var, 0.0)))
        return multi_out(it, [w.reshape(-1, 1), np.array([[ret]]),
                              np.array([[risk]])])

    help_text = (
        "[w, ret, risk] = portopt(mu, Sigma [, targetReturn])\n"
        "بهینه‌سازی مارکویتز: وزن‌های نامنفی با مجموع یک که واریانس سبد "
        "را کمینه می‌کنند؛ با targetReturn کمینهٔ واریانس در همان بازده "
        "هدف. mu بردار بازده مورد انتظار و Sigma ماتریس کوواریانس است؛ "
        "risk انحراف معیار سبد بهینه است. فروش استقراضی مجاز نیست.\n"
        "مثال: [w, ret, risk] = portopt([0.1; 0.2], diag([0.04 0.09]))")
    return {"portopt": (portopt, help_text, (-1, 3),
                        "مالی و اقتصادسنجی")}
