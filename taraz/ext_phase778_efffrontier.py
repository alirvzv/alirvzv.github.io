"""Phase 778: efffrontier -- analytic efficient frontier.

portopt solves one long-only target; efffrontier traces the whole
unconstrained (shorting allowed) mean-variance frontier in closed
form from A = 1'S^-1 1, B = 1'S^-1 mu, C = mu'S^-1 mu,
D = A*C - B^2: frontier variance at target return m is
(A*m^2 - 2*B*m + C)/D and weights are S^-1*(lambda*mu + gamma*1).
info carries the global-minimum-variance and tangency (max Sharpe
at the given risk-free rate) portfolios with weights, returns,
volatilities and the tangency Sharpe ratio.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def efffrontier(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "efffrontier دو تا چهار ورودی می‌خواهد: [risk, ret, "
                "weights, info] = efffrontier(mu, Sigma, nPoints, "
                "riskFree)")
        try:
            mu_arr = np.asarray(H["as_array"](a[0]), dtype=float)
            sigma = np.asarray(H["as_array"](a[1]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "efffrontier: mu و Sigma عددی‌اند") from None
        if mu_arr.size == 0 or min(mu_arr.shape) != 1:
            raise EvalError("efffrontier: mu بردار ناتهی است")
        mu = mu_arr.ravel()
        n = len(mu)
        if n < 2:
            raise EvalError(
                "efffrontier: دست‌کم دو دارایی لازم است")
        if sigma.shape != (n, n):
            raise EvalError(
                "efffrontier: Sigma ماتریس مربعی هم‌بعد با mu است")
        if not (np.all(np.isfinite(mu))
                and np.all(np.isfinite(sigma))):
            raise EvalError("efffrontier: ورودی‌ها متناهی‌اند")
        if np.max(np.abs(sigma - sigma.T)) > 1e-10 * max(
                1.0, np.max(np.abs(sigma))):
            raise EvalError("efffrontier: Sigma متقارن است")
        sigma = 0.5 * (sigma + sigma.T)
        n_points, risk_free = 20, 0.0
        for i, v in enumerate(a[2:]):
            try:
                x = float(H["scalar"](v))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "efffrontier: nPoints و riskFree اسکالرند") \
                    from None
            if i == 0:
                if x != int(x) or not 2 <= x <= 500:
                    raise EvalError(
                        "efffrontier: nPoints عدد صحیح میان ۲ و "
                        "۵۰۰ است")
                n_points = int(x)
            else:
                risk_free = x
        eig = np.linalg.eigvalsh(sigma)
        if eig[0] <= 1e-14 * max(1.0, eig[-1]):
            raise EvalError(
                "efffrontier: Sigma باید معین مثبت باشد؛ ماتریس "
                "کوواریانس وارون‌پذیر نیست")
        ones = np.ones(n)
        inv_ones = np.linalg.solve(sigma, ones)
        inv_mu = np.linalg.solve(sigma, mu)
        A = float(ones @ inv_ones)
        B = float(ones @ inv_mu)
        C = float(mu @ inv_mu)
        D = A * C - B * B
        if D <= 1e-12 * A * C:
            raise EvalError(
                "efffrontier: بازده‌های مورد انتظار همه برابرند؛ "
                "مرز کارا یک نقطه است")
        gmv_w = inv_ones / A
        gmv_ret = B / A
        gmv_risk = math.sqrt(1.0 / A)
        excess = mu - risk_free
        inv_excess = np.linalg.solve(sigma, excess)
        denom = float(ones @ inv_excess)
        if abs(denom) < 1e-16:
            raise EvalError(
                "efffrontier: پرتفوی مماس برای این نرخ بدون ریسک "
                "تعریف نمی‌شود")
        tan_w = inv_excess / denom
        tan_ret = float(tan_w @ mu)
        tan_risk = math.sqrt(float(tan_w @ sigma @ tan_w))
        top = max(float(mu.max()), tan_ret)
        if top <= gmv_ret:
            top = gmv_ret + 0.1
        targets = np.linspace(gmv_ret, top, n_points)
        weights = np.empty((n_points, n))
        risk = np.empty(n_points)
        for i, m in enumerate(targets):
            lam = (A * m - B) / D
            gam = (C - B * m) / D
            weights[i] = lam * inv_mu + gam * inv_ones
            var = (A * m * m - 2.0 * B * m + C) / D
            risk[i] = math.sqrt(max(var, 0.0))
        fields = ["gmvWeights", "gmvReturn", "gmvRisk",
                  "tangencyWeights", "tangencyReturn",
                  "tangencyRisk", "tangencySharpe", "riskFree"]
        row = {
            "gmvWeights": gmv_w.reshape(1, -1),
            "gmvReturn": num(gmv_ret), "gmvRisk": num(gmv_risk),
            "tangencyWeights": tan_w.reshape(1, -1),
            "tangencyReturn": num(tan_ret),
            "tangencyRisk": num(tan_risk),
            "tangencySharpe": num(
                (tan_ret - risk_free) / tan_risk),
            "riskFree": num(risk_free),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [risk.reshape(1, -1),
                              targets.reshape(1, -1), weights, info])

    return {
        "efffrontier": (
            efffrontier,
            "[risk, ret, weights, info] = efffrontier(mu, Sigma, "
            "nPoints, riskFree)\n"
            "مرز کارای میانگین–واریانس به صورت تحلیلی و بی‌قید "
            "(فروش استقراضی آزاد است): واریانس مرز در بازده هدف m "
            "از ثابت‌های A و B و C و D ماتریس وارون کوواریانس "
            "می‌آید و وزن‌ها ترکیب خطی Sigma^-1*mu و Sigma^-1*1 "
            "هستند. نقاط از پرتفوی کمینه‌واریانس سراسری تا بیشینهٔ "
            "بازده دارایی‌ها پخش می‌شوند؛ nPoints پیش‌فرض ۲۰ و "
            "riskFree پیش‌فرض صفر است. info پرتفوی کمینه‌واریانس و "
            "پرتفوی مماس (بیشینهٔ شارپ) با وزن و بازده و ریسک و "
            "نسبت شارپ را می‌دهد.\n"
            "مثال: [risk, ret, w, info] = efffrontier([0.1 0.2], "
            "[0.04 0; 0 0.09], 10, 0.02)",
            (-1, 4), "مالی و اقتصادسنجی"),
    }
