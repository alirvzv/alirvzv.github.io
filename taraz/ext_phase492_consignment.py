"""Phase 492: consignment-stock contract, decentralised vs central.

Supplier-owned stock sits at the retailer.  Lead demand is Normal;
the retailer bears shelf holding hr and shortage loss pr (its lost
margin), the supplier bears capital holding hs and shortage loss ps.
Left alone the retailer stocks to fractile pr/(pr+hr); the chain
optimum uses (pr+ps)/(pr+ps+hr+hs).  Both parties' expected costs
are computed under both levels, and the per-period transfer fee
range [feeLow, feeHigh] that makes centralised stocking a Pareto
improvement (retailer pays supplier) is reported; it is non-empty
exactly when centralisation saves money in total.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def consignment(it, a):
        if len(a) != 7:
            raise EvalError(
                "consignment هفت ورودی می‌خواهد: [S, cost, info] = "
                "consignment(mu, sigma, lead, hr, hs, pr, ps)")
        from scipy.stats import norm
        try:
            mu, sigma, lead, hr, hs, pr, ps = (
                float(H["scalar"](x)) for x in a)
        except EvalError:
            raise EvalError(
                "consignment: هر هفت ورودی باید اسکالر باشند") from None
        if not all(math.isfinite(v)
                   for v in (mu, sigma, lead, hr, hs, pr, ps)):
            raise EvalError("consignment: ورودی‌ها باید متناهی باشند")
        if mu < 0 or sigma < 0 or lead < 0:
            raise EvalError(
                "consignment: mu و sigma و lead نامنفی‌اند")
        if hr < 0 or hs < 0 or pr < 0 or ps < 0:
            raise EvalError(
                "consignment: هزینه‌های نگهداری و کمبود نامنفی‌اند")
        if pr + hr <= 0 or pr + ps <= 0 or hr + hs <= 0:
            raise EvalError(
                "consignment: مجموع هزینه‌های هر طرف باید مثبت باشد")

        sd = sigma * math.sqrt(lead)
        mean = mu * lead

        def level(cf):
            if sd == 0:
                return mean, 0.0
            z = float(norm.ppf(min(max(cf, 1e-15), 1 - 1e-15)))
            return mean + z * sd, z

        def party_costs(S, z):
            if sd == 0:
                on_hand = max(S - mean, 0.0)
                shortage = max(mean - S, 0.0)
            else:
                on_hand = sd * float(norm.pdf(z) + z * norm.cdf(z))
                shortage = sd * float(norm.pdf(z)
                                      - z * (1 - norm.cdf(z)))
            retailer = hr * on_hand + pr * shortage
            supplier = hs * on_hand + ps * shortage
            return retailer, supplier, on_hand, shortage

        cf_r = pr / (pr + hr) if pr + hr > 0 else 0.0
        cf_c = (pr + ps) / (pr + ps + hr + hs)
        s_dec, z_dec = level(cf_r)
        s_cen, z_cen = level(cf_c)
        r_dec, s_dec_cost, _, _ = party_costs(s_dec, z_dec)
        r_cen, s_cen_cost, oh_cen, sh_cen = party_costs(s_cen, z_cen)
        total_dec = r_dec + s_dec_cost
        total_cen = r_cen + s_cen_cost
        # Retailer pays supplier fee F: retailer accepts if
        # r_cen + F <= r_dec; supplier accepts if s_cen - F <= s_dec.
        fee_low = s_cen_cost - s_dec_cost
        fee_high = r_dec - r_cen
        info = H["StructArray"](
            ["Sretailer", "costDecentralised", "retailerCostCentral",
             "supplierCostCentral", "retailerCostDecentral",
             "supplierCostDecentral", "saving", "feeLow", "feeHigh",
             "paretoPossible", "fractileRetailer", "fractileCentral",
             "expOnHand", "expShortage"],
            [[{"Sretailer": np.array([[s_dec]]),
               "costDecentralised": np.array([[total_dec]]),
               "retailerCostCentral": np.array([[r_cen]]),
               "supplierCostCentral": np.array([[s_cen_cost]]),
               "retailerCostDecentral": np.array([[r_dec]]),
               "supplierCostDecentral": np.array([[s_dec_cost]]),
               "saving": np.array([[total_dec - total_cen]]),
               "feeLow": np.array([[fee_low]]),
               "feeHigh": np.array([[fee_high]]),
               "paretoPossible": H["logical_scalar"](
                   fee_low <= fee_high + 1e-12),
               "fractileRetailer": np.array([[cf_r]]),
               "fractileCentral": np.array([[cf_c]]),
               "expOnHand": np.array([[oh_cen]]),
               "expShortage": np.array([[sh_cen]])}]])
        return H["multi_out"](it, [np.array([[s_cen]]),
                                   np.array([[total_cen]]), info])

    help_text = (
        "[S, cost, info] = consignment(mu, sigma, lead, hr, hs, pr, ps)\n"
        "موجودی امانی: کالای فروشنده نزد خرده‌فروش می‌نشیند و تقاضای "
        "زمان تأمین نرمال با میانگین mu*lead است. خرده‌فروش هزینهٔ "
        "قفسه hr و زیان کمبود pr (حاشیهٔ ازدست‌رفته‌اش) را می‌برد و "
        "فروشنده هزینهٔ سرمایه hs و زیان کمبود ps را. خرده‌فروش تنها "
        "تا کسر pr/(pr+hr) انبار می‌کند، ولی بهینهٔ زنجیره کسر "
        "(pr+ps)/(pr+ps+hr+hs) است. هزینهٔ مورد انتظار هر دو طرف زیر "
        "هر دو سطح حساب می‌شود و بازهٔ حق انتقال هر دوره "
        "[feeLow, feeHigh] گزارش می‌شود که انبارش متمرکز را برای هر دو "
        "بهتر می‌کند؛ این بازه دقیقاً وقتی ناتهی است که تمرکز در مجموع "
        "صرفه دارد. خروجی تکی همان S متمرکز است.\n"
        "مثال: [S, cost, info] = consignment(50, 10, 2, 0.2, 0.8, 1, 9)")
    return {"consignment": (consignment, help_text, (7, 3),
                            "جعبه‌ابزار مهندسی صنایع")}
