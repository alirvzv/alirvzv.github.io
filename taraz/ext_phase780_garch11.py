"""Phase 780: garch11 -- GARCH(1,1) with diagnostics.

garch(y, p, q) fits the general Gaussian model; garch11 is the
focused (1,1) workhorse with an optional Student-t innovation
distribution, persistence and shock half-life, unconditional
variance, one-step variance forecast, standardised residuals and a
Ljung-Box statistic on their squares (remaining ARCH check).
Estimation is exact Gaussian/Student-t maximum likelihood with
stationarity alpha+beta < 1 enforced by reparameterisation and a
small deterministic multi-start grid.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def unpack(theta, dist):
        mean = theta[0]
        omega = math.exp(theta[1])
        total = 1.0 / (1.0 + math.exp(-theta[2])) * 0.999
        share = 1.0 / (1.0 + math.exp(-theta[3]))
        alpha = total * share
        beta = total * (1.0 - share)
        df = 2.1 + math.exp(theta[4]) if dist == "t" else None
        return mean, omega, alpha, beta, df

    def neg_loglik(theta, y, dist):
        from scipy import stats as _stats
        mean, omega, alpha, beta, df = unpack(theta, dist)
        eps = y - mean
        var = np.empty(len(y))
        var[0] = omega / max(1.0 - alpha - beta, 1e-9)
        for t in range(1, len(y)):
            var[t] = omega + alpha * eps[t - 1] ** 2 \
                + beta * var[t - 1]
        if np.any(var <= 0) or not np.all(np.isfinite(var)):
            return 1e18
        z = eps / np.sqrt(var)
        if dist == "t":
            ll = (_stats.t.logpdf(z * math.sqrt(df / (df - 2.0)),
                                  df)
                  + 0.5 * math.log(df / (df - 2.0))
                  - 0.5 * np.log(var))
        else:
            ll = -0.5 * (np.log(2.0 * math.pi) + np.log(var)
                         + z ** 2)
        value = -float(ll.sum())
        return value if math.isfinite(value) else 1e18

    def garch11(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "garch11 یک یا دو ورودی می‌خواهد: model = "
                "garch11(y, 'normal') یا garch11(y, 't')")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "garch11: y بردار بازده‌هاست") from None
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError("garch11: y بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError("garch11: y متناهی است")
        y = arr.ravel()
        if len(y) < 50:
            raise EvalError(
                "garch11: دست‌کم ۵۰ مشاهده لازم است")
        if len(y) > 20000:
            raise EvalError("garch11: حداکثر ۲۰۰۰۰ مشاهده است")
        dist = "normal"
        if len(a) == 2:
            t = H["text_of"](a[1])
            if t is None or t.strip().lower() not in ("normal", "t"):
                raise EvalError(
                    "garch11: توزیع نوآوری 'normal' یا 't' است")
            dist = t.strip().lower()
        sample_var = float(np.var(y, ddof=1))
        if sample_var == 0.0:
            raise EvalError("garch11: سری ثابت است؛ نوسانی نیست")
        from scipy import optimize as _opt
        best = None
        for total0, share0 in ((0.9, 0.1), (0.95, 0.05),
                               (0.8, 0.25), (0.6, 0.3)):
            theta0 = [float(y.mean()),
                      math.log(max(sample_var
                                   * (1.0 - total0), 1e-12)),
                      math.log(total0 / (0.999 - total0)),
                      math.log(share0 / (1.0 - share0))]
            if dist == "t":
                theta0.append(math.log(6.0))
            result = _opt.minimize(
                neg_loglik, theta0, args=(y, dist),
                method="Nelder-Mead",
                options={"maxiter": 2000, "xatol": 1e-8,
                         "fatol": 1e-8})
            if best is None or result.fun < best.fun:
                best = result
        mean, omega, alpha, beta, df = unpack(best.x, dist)
        eps = y - mean
        var = np.empty(len(y))
        var[0] = omega / max(1.0 - alpha - beta, 1e-9)
        for t in range(1, len(y)):
            var[t] = omega + alpha * eps[t - 1] ** 2 \
                + beta * var[t - 1]
        std_resid = eps / np.sqrt(var)
        sq = std_resid ** 2 - np.mean(std_resid ** 2)
        n = len(y)
        lb_q = 0.0
        for k in range(1, 11):
            rho = float(sq[k:] @ sq[:-k] / (sq @ sq))
            lb_q += rho ** 2 / (n - k)
        lb_q *= n * (n + 2)
        persistence = alpha + beta
        loglik = -float(best.fun)
        n_params = 5 if dist == "t" else 4
        fields = ["mean", "omega", "alpha", "beta", "persistence",
                  "halfLife", "unconditionalVar", "forecastVar",
                  "logLikelihood", "aic", "bic", "df",
                  "conditionalVar", "stdResiduals",
                  "ljungBoxSq10", "distribution"]
        row = {
            "mean": num(mean), "omega": num(omega),
            "alpha": num(alpha), "beta": num(beta),
            "persistence": num(persistence),
            "halfLife": num(math.log(0.5) / math.log(persistence)
                            if 0 < persistence < 1 else math.inf),
            "unconditionalVar": num(omega / (1.0 - persistence)),
            "forecastVar": num(omega + alpha * eps[-1] ** 2
                               + beta * var[-1]),
            "logLikelihood": num(loglik),
            "aic": num(2 * n_params - 2 * loglik),
            "bic": num(n_params * math.log(n) - 2 * loglik),
            "df": num(df if df is not None else math.inf),
            "conditionalVar": var.reshape(1, -1),
            "stdResiduals": std_resid.reshape(1, -1),
            "ljungBoxSq10": num(lb_q),
            "distribution": dist,
        }
        return multi_out(it, [StructArray(fields, [[row]])])

    return {
        "garch11": (
            garch11,
            "model = garch11(y, 'normal')  یا  garch11(y, 't')\n"
            "برآورد GARCH(1,1) با بیشینهٔ درست‌نمایی دقیق: "
            "sigma2(t) = omega + alpha*eps(t-1)^2 + "
            "beta*sigma2(t-1) و میانگین هم برآورد می‌شود؛ "
            "ایستایی alpha+beta<1 با بازپارامتری‌سازی تحمیل و "
            "بهینه‌سازی از چند نقطهٔ آغاز قطعی انجام می‌شود. "
            "توزیع نوآوری نرمال (پیش‌فرض) یا تیِ استیودنت با "
            "درجهٔ آزادی برآوردی است. model پارامترها، ماندگاری "
            "alpha+beta، نیم‌عمر شوک، واریانس نامشروط، پیش‌بینی "
            "واریانس گام بعد، درست‌نمایی و AIC و BIC، واریانس‌های "
            "شرطی، باقیمانده‌های استاندارد و آمارهٔ لیانگ–باکس "
            "مربع آن‌ها (وارسی ARCH باقی‌مانده) را می‌دهد.\n"
            "مثال: model = garch11([0.4 -0.8 1.2 -0.3 0.1 -1.5 "
            "0.7 -0.2 0.9 -0.6 0.3 -0.4 1.8 -1.1 0.5 -0.7 0.2 "
            "-0.9 1.4 -0.5 0.6 -0.1 0.8 -1.3 0.4 -0.6 1.0 -0.8 "
            "0.3 -0.2 0.7 -1.0 0.5 -0.4 1.6 -0.9 0.2 -0.3 0.9 "
            "-0.7 0.1 -0.5 1.1 -0.6 0.4 -0.8 0.6 -0.2 1.3 -1.2 "
            "0.5 -0.4 0.8 -0.9 0.3 -0.1 1.5 -0.7 0.6 -0.5])",
            (-1, 1), "مالی و اقتصادسنجی"),
    }
