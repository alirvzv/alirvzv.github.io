"""Phase 491: vendor-managed inventory vs traditional ordering.

Normal demand (mu, sigma) per period, replenishment lead L.  Under
traditional ordering the retailer reviews every T periods and orders
from forecasts, so protection interval is L + T and forecast error
inflates demand sd by factor (1 + forecastErr).  Under VMI the vendor
sees point-of-sale demand and replenishes continuously: protection
interval L, true sigma.  Each regime runs its optimal base stock
(critical fractile p/(p+h)); the saving is the most the retailer
should pay per period as a VMI fee (break-even fee), and the net
gain after an optional fee input is reported.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vendor_managed(it, a):
        if len(a) not in (7, 8):
            raise EvalError(
                "vendor_managed هفت یا هشت ورودی می‌خواهد: "
                "[S, cost, info] = vendor_managed(mu, sigma, lead, "
                "review, forecastErr, h, p, fee)")
        from scipy.stats import norm
        try:
            vals = [float(H["scalar"](x)) for x in a]
        except EvalError:
            raise EvalError(
                "vendor_managed: همهٔ ورودی‌ها باید اسکالر باشند") from None
        mu, sigma, lead, review, ferr, h, p = vals[:7]
        fee = vals[7] if len(vals) == 8 else 0.0
        if not all(math.isfinite(v) for v in vals):
            raise EvalError("vendor_managed: ورودی‌ها باید متناهی باشند")
        if mu < 0 or sigma < 0:
            raise EvalError("vendor_managed: mu و sigma نامنفی‌اند")
        if lead < 0 or review < 0 or ferr < 0:
            raise EvalError(
                "vendor_managed: lead و review و forecastErr نامنفی‌اند")
        if h < 0 or p <= 0 or fee < 0:
            raise EvalError(
                "vendor_managed: h و fee نامنفی و p مثبت است")
        if h == 0 and sigma > 0:
            raise EvalError(
                "vendor_managed: با h=0 سطح پایهٔ بهینه بی‌نهایت است")

        cf = p / (p + h) if h > 0 else 1.0
        z = float(norm.ppf(cf)) if h > 0 else 0.0

        def regime(prot, sd_period):
            sd = sd_period * math.sqrt(prot)
            S = mu * prot + z * sd
            on_hand = sd * float(norm.pdf(z) + z * norm.cdf(z))
            shortage = sd * float(norm.pdf(z) - z * (1 - norm.cdf(z)))
            return S, h * on_hand + p * shortage, on_hand, shortage, sd

        s_vmi, c_vmi, oh_vmi, sh_vmi, sd_vmi = regime(lead, sigma)
        s_tr, c_tr, oh_tr, sh_tr, sd_tr = regime(
            lead + review, sigma * (1.0 + ferr))
        saving = c_tr - c_vmi
        total_vmi = c_vmi + fee
        info = H["StructArray"](
            ["Sretailer", "costTraditional", "saving", "savingPct",
             "breakEvenFee", "fee", "netGain", "adopt", "safetyVmi",
             "safetyTraditional", "expShortageVmi",
             "expShortageTraditional", "fillRateVmi",
             "fillRateTraditional"],
            [[{"Sretailer": np.array([[s_tr]]),
               "costTraditional": np.array([[c_tr]]),
               "saving": np.array([[saving]]),
               "savingPct": np.array([[
                   100.0 * saving / c_tr if c_tr > 0 else 0.0]]),
               "breakEvenFee": np.array([[saving]]),
               "fee": np.array([[fee]]),
               "netGain": np.array([[saving - fee]]),
               "adopt": H["logical_scalar"](fee < saving),
               "safetyVmi": np.array([[z * sd_vmi]]),
               "safetyTraditional": np.array([[z * sd_tr]]),
               "expShortageVmi": np.array([[sh_vmi]]),
               "expShortageTraditional": np.array([[sh_tr]]),
               "fillRateVmi": np.array([[
                   1.0 - sh_vmi / mu if mu > 0 else 1.0]]),
               "fillRateTraditional": np.array([[
                   1.0 - sh_tr / mu if mu > 0 else 1.0]])}]])
        return H["multi_out"](it, [np.array([[s_vmi]]),
                                   np.array([[total_vmi]]), info])

    help_text = (
        "[S, cost, info] = vendor_managed(mu, sigma, lead, review, "
        "forecastErr, h, p, fee)\n"
        "موجودی مدیریت‌شده توسط فروشنده در برابر سفارش سنتی: تقاضای هر "
        "دوره نرمال (mu,sigma) و زمان تأمین lead است. در روش سنتی "
        "خرده‌فروش هر review دوره بازبینی و بر پایهٔ پیش‌بینی سفارش "
        "می‌دهد، پس بازهٔ حفاظت lead+review و انحراف تقاضا به نسبت "
        "forecastErr باد می‌کند؛ در VMI فروشنده تقاضای نقطهٔ فروش را "
        "می‌بیند و پیوسته تأمین می‌کند، پس بازهٔ حفاظت lead و sigma "
        "واقعی است. هر دو رژیم سطح پایهٔ بهینهٔ خود را با کسر بحرانی "
        "p/(p+h) می‌رانند (h نگهداری، p کمبود). صرفه‌جویی همان بیشترین "
        "حق‌الزحمهٔ VMI در هر دوره است که می‌ارزد پرداخت شود "
        "(breakEvenFee) و fee اختیاری سود خالص و حکم adopt را می‌دهد. "
        "خروجی تکی همان S رژیم VMI است.\n"
        "مثال: [S, cost, info] = vendor_managed(100, 20, 2, 1, 0.25, "
        "1, 9, 5)")
    return {"vendor_managed": (vendor_managed, help_text, (-1, 3),
                               "جعبه‌ابزار مهندسی صنایع")}
