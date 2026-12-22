"""Phase 493: stock-or-dropship assortment decision.

Season demand Normal(mu, sigma^2).  Stocking Q costs co per leftover
unit; a short unit either is lost at penalty p, or, if the dropship
programme (fixed fee F per season) is adopted, is fulfilled by the
supplier at premium d per unit plus delay penalty delay per unit.
Adoption replaces the underage cost p by min(p, d+delay) in the
newsvendor fractile; total expected costs of both regimes (fee
included) decide adoption.  d+delay >= p can never pay.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def dropship(it, a):
        if len(a) not in (6, 7):
            raise EvalError(
                "dropship شش یا هفت ورودی می‌خواهد: [Q, cost, info] = "
                "dropship(mu, sigma, co, p, premium, fee, delay)")
        from scipy.stats import norm
        try:
            vals = [float(H["scalar"](x)) for x in a]
        except EvalError:
            raise EvalError("dropship: همهٔ ورودی‌ها اسکالرند") from None
        mu, sigma, co, p, premium, fee = vals[:6]
        delay = vals[6] if len(vals) == 7 else 0.0
        if not all(math.isfinite(v) for v in vals):
            raise EvalError("dropship: ورودی‌ها باید متناهی باشند")
        if mu < 0 or sigma < 0:
            raise EvalError("dropship: mu و sigma نامنفی‌اند")
        if co <= 0 or p <= 0:
            raise EvalError("dropship: co و p باید مثبت باشند")
        if premium < 0 or fee < 0 or delay < 0:
            raise EvalError(
                "dropship: premium و fee و delay نامنفی‌اند")

        def regime(cu):
            cf = cu / (cu + co)
            if sigma == 0:
                return mu, cf, 0.0, 0.0, 0.0
            z = float(norm.ppf(cf))
            q = max(0.0, mu + sigma * z)
            z = (q - mu) / sigma
            short = sigma * float(norm.pdf(z) - z * (1 - norm.cdf(z)))
            left = sigma * float(norm.pdf(z) + z * norm.cdf(z))
            return q, cf, short, left, cu * short + co * left

        q_no, cf_no, sh_no, left_no, c_no = regime(p)
        cu_drop = min(p, premium + delay)
        q_dr, cf_dr, sh_dr, left_dr, c_dr_var = regime(cu_drop)
        c_dr = c_dr_var + fee
        adopt = c_dr < c_no - 1e-12
        q = q_dr if adopt else q_no
        cost = c_dr if adopt else c_no
        info = H["StructArray"](
            ["adopt", "QnoDropship", "costNoDropship", "Qdropship",
             "costDropship", "saving", "breakEvenFee", "expDropshipUnits",
             "expShortage", "expLeftover", "fractile", "fillFromStock"],
            [[{"adopt": H["logical_scalar"](adopt),
               "QnoDropship": np.array([[q_no]]),
               "costNoDropship": np.array([[c_no]]),
               "Qdropship": np.array([[q_dr]]),
               "costDropship": np.array([[c_dr]]),
               "saving": np.array([[c_no - cost]]),
               "breakEvenFee": np.array([[c_no - c_dr_var]]),
               "expDropshipUnits": np.array([[
                   sh_dr if adopt and premium + delay < p else 0.0]]),
               "expShortage": np.array([[
                   0.0 if adopt and premium + delay < p
                   else (sh_dr if adopt else sh_no)]]),
               "expLeftover": np.array([[
                   left_dr if adopt else left_no]]),
               "fractile": np.array([[cf_dr if adopt else cf_no]]),
               "fillFromStock": np.array([[
                   1.0 - (sh_dr if adopt else sh_no) / mu
                   if mu > 0 else 1.0]])}]])
        return H["multi_out"](it, [np.array([[q]]),
                                   np.array([[cost]]), info])

    help_text = (
        "[Q, cost, info] = dropship(mu, sigma, co, p, premium, fee, "
        "delay)\n"
        "تصمیم انبارش یا دراپ‌شیپینگ: تقاضای فصل نرمال (mu,sigma) است، "
        "هر واحد مانده co هزینه دارد و هر واحد کم یا با جریمهٔ p از دست "
        "می‌رود یا، اگر برنامهٔ دراپ‌شیپ با حق ثابت fee در فصل پذیرفته "
        "شود، تأمین‌کننده آن را با اضافه‌بهای premium و جریمهٔ تأخیر "
        "delay هر واحد می‌فرستد. پذیرش هزینهٔ کمبود را از p به "
        "min(p, premium+delay) می‌رساند و کسر بحرانی روزنامه‌فروش را "
        "پایین می‌آورد؛ هزینهٔ مورد انتظار هر دو رژیم با fee تصمیم "
        "adopt را می‌سازد و breakEvenFee بیشترین fee سودآور است. اگر "
        "premium+delay >= p برنامه هرگز نمی‌ارزد. خروجی تکی همان Q "
        "رژیم برگزیده است.\n"
        "مثال: [Q, cost, info] = dropship(100, 30, 2, 20, 6, 10, 1)")
    return {"dropship": (dropship, help_text, (-1, 3),
                         "جعبه‌ابزار مهندسی صنایع")}
