"""Phase 783: mertoncredit -- Merton structural credit model.

Equity is a call on firm assets: E = V*N(d1) - D*exp(-rT)*N(d2)
with sigma_E = (V/E)*N(d1)*sigma_V.  Given observed equity value
and volatility, debt face D, horizon T and risk-free r, the two
equations are solved for asset value V and asset volatility
sigma_V by bounded Newton iteration.  info gives the
distance-to-default, risk-neutral default probability N(-DD),
the risky-debt value and the implied credit spread.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, name):
        try:
            x = float(H["scalar"](v))
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                f"mertoncredit: {name} اسکالر عددی است") from None
        if not math.isfinite(x):
            raise EvalError(f"mertoncredit: {name} متناهی است")
        return x

    def ncdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def mertoncredit(it, a):
        if len(a) != 5:
            raise EvalError(
                "mertoncredit پنج ورودی می‌خواهد: [pd, info] = "
                "mertoncredit(equityValue, equityVol, debt, T, r)")
        E = scalar(a[0], "equityValue ارزش بازار سهام")
        sigma_e = scalar(a[1], "equityVol نوسان سهام")
        D = scalar(a[2], "debt ارزش اسمی بدهی")
        T = scalar(a[3], "T افق (سال)")
        r = scalar(a[4], "r نرخ بدون ریسک")
        if E <= 0 or D <= 0:
            raise EvalError(
                "mertoncredit: equityValue و debt مثبت‌اند")
        if sigma_e <= 0:
            raise EvalError("mertoncredit: equityVol مثبت است")
        if T <= 0:
            raise EvalError("mertoncredit: T مثبت است (سال)")

        def equations(V, sigma_v):
            d1 = (math.log(V / D) + (r + 0.5 * sigma_v ** 2) * T) \
                / (sigma_v * math.sqrt(T))
            d2 = d1 - sigma_v * math.sqrt(T)
            equity = V * ncdf(d1) - D * math.exp(-r * T) * ncdf(d2)
            vol = (V / E) * ncdf(d1) * sigma_v
            return equity - E, vol - sigma_e, d1, d2

        V = E + D * math.exp(-r * T)
        sigma_v = sigma_e * E / V
        converged = False
        for _ in range(100):
            f1, f2, d1, d2 = equations(V, sigma_v)
            if abs(f1) < 1e-12 * max(E, 1.0) and abs(f2) < 1e-12:
                converged = True
                break
            h_v = 1e-6 * V
            h_s = 1e-6 * max(sigma_v, 1e-4)
            g1, g2, _, _ = equations(V + h_v, sigma_v)
            k1, k2, _, _ = equations(V, sigma_v + h_s)
            j11, j21 = (g1 - f1) / h_v, (g2 - f2) / h_v
            j12, j22 = (k1 - f1) / h_s, (k2 - f2) / h_s
            det = j11 * j22 - j12 * j21
            if det == 0.0:
                break
            step_v = (f1 * j22 - f2 * j12) / det
            step_s = (j11 * f2 - j21 * f1) / det
            # Damped step keeps V and sigma_v positive.
            scale = 1.0
            while scale > 1e-6 and (V - scale * step_v <= 0
                                     or sigma_v
                                     - scale * step_s <= 0):
                scale *= 0.5
            V -= scale * step_v
            sigma_v -= scale * step_s
        if not converged:
            f1, f2, d1, d2 = equations(V, sigma_v)
            if abs(f1) > 1e-8 * max(E, 1.0) or abs(f2) > 1e-8:
                raise EvalError(
                    "mertoncredit: حل دستگاه ارزش و نوسان دارایی "
                    "همگرا نشد؛ ورودی‌ها را وارسی کنید")
        dd = (math.log(V / D) + (r - 0.5 * sigma_v ** 2) * T) \
            / (sigma_v * math.sqrt(T))
        pd = ncdf(-dd)
        debt_value = (V * ncdf(-d1)
                      + D * math.exp(-r * T) * ncdf(d2))
        spread = -math.log(debt_value / D) / T - r \
            if debt_value > 0 else math.inf
        fields = ["assetValue", "assetVol", "distanceToDefault",
                  "debtValue", "creditSpread", "leverage"]
        row = {
            "assetValue": num(V), "assetVol": num(sigma_v),
            "distanceToDefault": num(dd),
            "debtValue": num(debt_value),
            "creditSpread": num(spread),
            "leverage": num(D / V),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(pd), info])

    return {
        "mertoncredit": (
            mertoncredit,
            "[pd, info] = mertoncredit(equityValue, equityVol, "
            "debt, T, r)\n"
            "مدل ساختاری ریسک اعتباری مرتون: سهام اختیار خرید روی "
            "دارایی شرکت است و از ارزش و نوسان مشاهده‌شدهٔ سهام، "
            "ارزش اسمی بدهی debt و افق T، دستگاه دو معادلهٔ ارزش "
            "و نوسان دارایی با نیوتن میرا حل می‌شود. pd احتمال "
            "نکول خنثی‌ریسک N(-DD) است و info ارزش و نوسان "
            "دارایی، فاصله تا نکول، ارزش بدهی ریسکی، اسپرد "
            "اعتباری ضمنی و اهرم D/V را می‌دهد.\n"
            "مثال: [pd, info] = mertoncredit(42.76022625776717, "
            "0.6798650600100612, 80, 1, 0.03)",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
