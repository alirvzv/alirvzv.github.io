"""Phase 775: nelsonsiegel -- Nelson-Siegel yield-curve fitting.

y(tau) = b0 + b1*L1 + b2*L2 with L1 = (1-exp(-tau/lambda)) /
(tau/lambda) and L2 = L1 - exp(-tau/lambda).  For fixed lambda the
betas are linear least squares, so lambda is profiled out and
minimised by a bounded golden-section search over log(lambda).
info carries the betas, lambda, fitted yields, residuals, RMSE,
the instantaneous forward curve f(tau) = b0 + b1*exp(-tau/lambda)
+ b2*(tau/lambda)*exp(-tau/lambda), and the short/long limits
b0+b1 and b0.  An optional evaluation grid returns yields there.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                f"nelsonsiegel: {name} بردار عددی است") from None
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"nelsonsiegel: {name} بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"nelsonsiegel: {name} متناهی است")
        return arr.ravel()

    def loadings(tau, lam):
        x = tau / lam
        e = np.exp(-x)
        l1 = np.where(x > 1e-12, (1.0 - e) / np.maximum(x, 1e-300),
                      1.0 - x / 2.0)
        return l1, l1 - e

    def fit(tau, y, lam):
        l1, l2 = loadings(tau, lam)
        design = np.column_stack([np.ones_like(tau), l1, l2])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ beta
        return beta, float(resid @ resid)

    def nelsonsiegel(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "nelsonsiegel دو یا سه ورودی می‌خواهد: [yhat, info] "
                "= nelsonsiegel(tau, yields, tauEval)")
        tau = vector(a[0], "tau سررسیدها (سال)")
        y = vector(a[1], "yields بازده‌ها (اعشاری)")
        if tau.shape != y.shape:
            raise EvalError(
                "nelsonsiegel: tau و yields هم‌طول‌اند")
        if len(tau) < 4:
            raise EvalError(
                "nelsonsiegel: دست‌کم چهار نقطه لازم است "
                "(سه بتا و لامبدا)")
        if np.any(tau <= 0):
            raise EvalError("nelsonsiegel: tau مثبت است (سال)")
        tau_eval = tau
        if len(a) == 3:
            tau_eval = vector(a[2], "tauEval شبکهٔ ارزیابی")
            if np.any(tau_eval <= 0):
                raise EvalError(
                    "nelsonsiegel: tauEval مثبت است (سال)")
        # The profile SSE in lambda is not unimodal, so scan a
        # log grid first, then golden-section refine the best cell.
        grid = np.linspace(math.log(0.05), math.log(30.0), 400)
        sses = [fit(tau, y, math.exp(g))[1] for g in grid]
        best = int(np.argmin(sses))
        lo = grid[max(best - 1, 0)]
        hi = grid[min(best + 1, len(grid) - 1)]
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        c = hi - inv_phi * (hi - lo)
        d = lo + inv_phi * (hi - lo)
        fc = fit(tau, y, math.exp(c))[1]
        fd = fit(tau, y, math.exp(d))[1]
        for _ in range(200):
            if hi - lo < 1e-13:
                break
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - inv_phi * (hi - lo)
                fc = fit(tau, y, math.exp(c))[1]
            else:
                lo, c, fc = c, d, fd
                d = lo + inv_phi * (hi - lo)
                fd = fit(tau, y, math.exp(d))[1]
        lam = math.exp(0.5 * (lo + hi))
        beta, sse = fit(tau, y, lam)
        l1, l2 = loadings(tau, lam)
        fitted = beta[0] + beta[1] * l1 + beta[2] * l2
        l1e, l2e = loadings(tau_eval, lam)
        yhat = beta[0] + beta[1] * l1e + beta[2] * l2e
        x = tau / lam
        forward = (beta[0] + beta[1] * np.exp(-x)
                   + beta[2] * x * np.exp(-x))
        fields = ["beta", "lambda", "fitted", "residuals", "rmse",
                  "forwardRates", "shortRate", "longRate"]
        row = {
            "beta": beta.reshape(1, -1), "lambda": num(lam),
            "fitted": fitted.reshape(1, -1),
            "residuals": (y - fitted).reshape(1, -1),
            "rmse": num(math.sqrt(sse / len(tau))),
            "forwardRates": forward.reshape(1, -1),
            "shortRate": num(beta[0] + beta[1]),
            "longRate": num(beta[0]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [yhat.reshape(1, -1), info])

    return {
        "nelsonsiegel": (
            nelsonsiegel,
            "[yhat, info] = nelsonsiegel(tau, yields, tauEval)\n"
            "برازش منحنی بازده نلسون–سیگل "
            "y(tau) = b0 + b1*L1 + b2*L2 با "
            "L1 = (1-exp(-tau/lambda))/(tau/lambda) و "
            "L2 = L1 - exp(-tau/lambda)؛ برای lambda ثابت بتاها "
            "کمترین مربعات خطی‌اند و lambda با پویش شبکه‌ای "
            "log(lambda) و پالایش مقطع طلایی کران‌دار بهینه "
            "می‌شود. بازده‌ها "
            "اعشاری‌اند (۰٫۰۵ یعنی پنج درصد). info بتاها، lambda، "
            "بازده‌های برازش‌شده و باقیمانده و RMSE، نرخ‌های آتی "
            "لحظه‌ای، نرخ کوتاه b0+b1 و نرخ بلند b0 را می‌دهد؛ "
            "yhat روی tauEval اختیاری وگرنه روی همان tau است.\n"
            "مثال: [yhat, info] = nelsonsiegel([0.25 0.5 1 2 3 5 "
            "7 10], [0.031 0.034 0.038 0.042 0.045 0.047 0.048 "
            "0.049])",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
