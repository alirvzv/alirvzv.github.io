"""Phase 856: auctionformats -- auction format revenue analysis.

Stronger, analytic sibling of auction: n risk-neutral bidders
with iid values F(v)=v^alpha on [0,1] (alpha=1 uniform) and a
reserve price r.  By revenue equivalence the first-price,
second-price (Vickrey), English, Dutch and all-pay formats all
yield the same expected revenue, computed exactly by quadrature
of the second-price payment identity
  R(r) = r*(1-F(r)^n) + int_r^1 [1 - F^n - n(1-F)F^(n-1)] dt.
The Myerson optimal reserve solves the virtual value
v - (1-F(v))/f(v) = 0.  Bid functions: first-price/Dutch
b(v) = v - int_r^v F(t)^(n-1) dt / F(v)^(n-1), all-pay
b(v) = int_r^v t d(F(t)^(n-1)).  A seeded Monte-Carlo of the
second-price format cross-checks the analytic revenue.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def auctionformats(it, a):
        if not 1 <= len(a) <= 5:
            raise EvalError(
                "auctionformats یک تا پنج ورودی می‌خواهد: "
                "[out, info] = auctionformats(nBidders, alpha, "
                "reserve, trials, seed)")
        vals = []
        for idx, name in enumerate(
                ("nBidders", "alpha", "reserve", "trials", "seed")):
            if len(a) > idx:
                try:
                    vals.append(float(H["scalar"](a[idx])))
                except Exception:
                    raise EvalError(f"auctionformats: {name} عدد "
                                    "اسکالر است") from None
        n = vals[0]
        if n != int(n) or not 1 <= n <= 10000:
            raise EvalError("auctionformats: nBidders عدد صحیح "
                            "میان ۱ و ۱۰۰۰۰ است")
        n = int(n)
        alpha = vals[1] if len(vals) > 1 else 1.0
        if not 0 < alpha <= 100 or not math.isfinite(alpha):
            raise EvalError("auctionformats: alpha میان ۰ و ۱۰۰ "
                            "است")
        reserve = vals[2] if len(vals) > 2 else 0.0
        if not 0 <= reserve < 1:
            raise EvalError("auctionformats: reserve میان ۰ و ۱ "
                            "است")
        trials = vals[3] if len(vals) > 3 else 200000
        if trials != int(trials) or not 1000 <= trials <= 5000000:
            raise EvalError("auctionformats: trials میان ۱۰۰۰ و "
                            "۵۰۰۰۰۰۰ است")
        trials = int(trials)
        seed = vals[4] if len(vals) > 4 else 1
        if seed != int(seed) or not 0 <= seed <= 2 ** 31 - 1:
            raise EvalError("auctionformats: seed عدد صحیح نامنفی "
                            "است")
        seed = int(seed)

        def F(v):
            return np.power(np.clip(v, 0, 1), alpha)

        def revenue(r):
            # Gauss-Legendre quadrature on [r, 1].
            x, w = np.polynomial.legendre.leggauss(400)
            t = 0.5 * (1 - r) * x + 0.5 * (1 + r)
            ft = F(t)
            integrand = 1 - ft ** n - n * (1 - ft) * ft ** (n - 1) \
                if n > 1 else np.zeros_like(t)
            return float(r * (1 - F(r) ** n)
                         + 0.5 * (1 - r) * np.sum(w * integrand))

        def virtual(v):
            if v <= 0:
                return -1.0
            f = alpha * v ** (alpha - 1)
            return v - (1 - v ** alpha) / f

        lo, hi = 1e-12, 1.0
        if virtual(hi) <= 0:
            r_star = 1.0
        else:
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if virtual(mid) < 0:
                    lo = mid
                else:
                    hi = mid
            r_star = 0.5 * (lo + hi)
        rev = revenue(reserve)
        rev_star = revenue(r_star)
        sale_prob = float(1 - F(reserve) ** n)
        # E[max value * 1(max >= r)] = r*P + int_r^1 (1-F^n) dt
        x, w = np.polynomial.legendre.leggauss(400)
        t = 0.5 * (1 - reserve) * x + 0.5 * (1 + reserve)
        exp_winner = float(reserve * sale_prob + 0.5
                           * (1 - reserve)
                           * np.sum(w * (1 - F(t) ** n)))
        # Bid functions on a grid.
        grid = np.linspace(0, 1, 21)
        bid_first = np.zeros(21)
        bid_allpay = np.zeros(21)
        gx, gw = np.polynomial.legendre.leggauss(200)
        for i, v in enumerate(grid):
            if v <= reserve:
                bid_first[i] = reserve if v > 0 else 0.0
                bid_allpay[i] = 0.0
                continue
            tt = 0.5 * (v - reserve) * gx + 0.5 * (v + reserve)
            integral = 0.5 * (v - reserve) * np.sum(
                gw * F(tt) ** (n - 1)) if n > 1 else (v - reserve)
            bid_first[i] = v - integral / F(v) ** (n - 1) \
                if n > 1 else reserve
            # all-pay: int_r^v t (n-1) F^(n-2) f dt
            if n > 1:
                dens = (n - 1) * F(tt) ** (n - 2) \
                    * alpha * tt ** (alpha - 1)
                bid_allpay[i] = 0.5 * (v - reserve) * np.sum(
                    gw * tt * dens)
            else:
                bid_allpay[i] = 0.0
        # Seeded Monte-Carlo cross-check, second-price format.
        rng = np.random.default_rng(seed)
        draws = rng.random((trials, n)) ** (1.0 / alpha)
        top2 = np.partition(draws, -2, axis=1)[:, -2:] \
            if n > 1 else draws
        highest = top2.max(axis=1)
        second = top2.min(axis=1) if n > 1 else np.zeros(trials)
        payment = np.where(highest >= reserve,
                           np.maximum(reserve, second), 0.0)
        sim_rev = float(payment.mean())
        sim_se = float(payment.std(ddof=1) / math.sqrt(trials))
        fields = ["revenue", "revenuesByFormat", "optimalReserve",
                  "revenueAtOptimal", "saleProb",
                  "expectedWinnerValue", "winnerSurplus",
                  "simRevenue", "simStdErr", "nBidders", "alpha",
                  "reserve"]
        out = StructArray(fields, [[{
            "revenue": num(rev),
            # first, second, english, dutch, all-pay: equal by
            # revenue equivalence.
            "revenuesByFormat": np.array([[rev] * 5], dtype=float),
            "optimalReserve": num(r_star),
            "revenueAtOptimal": num(rev_star),
            "saleProb": num(sale_prob),
            "expectedWinnerValue": num(exp_winner),
            "winnerSurplus": num(exp_winner - rev),
            "simRevenue": num(sim_rev),
            "simStdErr": num(sim_se),
            "nBidders": num(n),
            "alpha": num(alpha),
            "reserve": num(reserve),
        }]])
        info = StructArray(
            ["bidValues", "bidFirstPrice", "bidAllPay", "formats"],
            [[{
                "bidValues": np.array([grid], dtype=float),
                "bidFirstPrice": np.array([bid_first], dtype=float),
                "bidAllPay": np.array([bid_allpay], dtype=float),
                "formats": "first second english dutch allpay",
            }]])
        return multi_out(it, [out, info])

    return {"auctionformats": (
        auctionformats,
        "[out, info] = auctionformats(nBidders, alpha, reserve, "
        "trials, seed)\n"
        "تحلیل تحلیلی قالب‌های مزایده: n پیشنهاددهندهٔ خنثی به "
        "ریسک با ارزش‌های مستقل هم‌توزیع F(v)=v^alpha روی [0,1] "
        "(alpha=1 یکنواخت) و قیمت ذخیرهٔ reserve. به برابری "
        "درآمد، هر پنج قالب قیمت‌اول، قیمت‌دوم (ویکری)، انگلیسی، "
        "هلندی و همه‌پرداخت درآمد مورد انتظار یکسانی دارند که با "
        "انتگرال‌گیری دقیق از هویت پرداخت قیمت‌دوم حساب می‌شود؛ "
        "ذخیرهٔ بهینهٔ مایرسون از صفرشدن ارزش مجازی "
        "v-(1-F(v))/f(v) به دست می‌آید. info تابع پیشنهاد تعادلی "
        "قیمت‌اول/هلندی و همه‌پرداخت را روی شبکهٔ ارزش می‌دهد و "
        "شبیه‌سازی مونت‌کارلوی بذردار قالب قیمت‌دوم درآمد "
        "تحلیلی را وارسی می‌کند. این گونهٔ قوی‌تر auction است: "
        "به جای یک حراج منفرد، طراحی قالب و ذخیرهٔ بهینه را "
        "تحلیل می‌کند.\n"
        "مثال: [out, info] = auctionformats(5, 1, 0.2)",
        (-1, 2), "ورزش و بازی")}
