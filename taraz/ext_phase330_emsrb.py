"""Phase 330: EMSR-b seat protection with overbooking.

Classes are ordered by descending fare f_1 > f_2 > ... with
Normal demand (mu_j, sigma_j), capacity C.  EMSR-b (Belobaba)
protects y_j seats for classes 1..j jointly against class j+1:
with demand-weighted fare fbar_j = sum_{i<=j} f_i mu_i /
sum_{i<=j} mu_i and aggregate demand Normal(sum mu_i,
sum sigma_i^2) over i<=j,

    P(D_{1..j} > y_j) = f_{j+1} / fbar_j,

the Littlewood rule applied to the aggregate -- which is what
distinguishes EMSR-b from EMSR-a's pairwise protections.
Booking limit for class j is C - y_{j-1} (nested).

Optional overbooking: with show probability q and denied-boarding
cost d, the authorised capacity A >= C maximises, at the
demand-weighted average fare fbar,

    fbar * E[min(S, C)] - d * E[(S - C)+],   S ~ Bin(A, q),

evaluated exactly from the binomial pmf; booking limits are then
nested against A instead of C.  (overbook in the core sizes a
single fare class; here the pad feeds the nested limits.)
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"emsrb: {name} باید بردار عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"emsrb: {name} باید بردار عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"emsrb: {name} بردار ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"emsrb: {name} مقدار نامتناهی یا NaN دارد")
        return a.ravel()

    def emsrb(it, a):
        if len(a) not in (4, 6):
            raise EvalError(
                "emsrb چهار یا شش ورودی می‌خواهد: "
                "[protect, limits, info] = emsrb(fares, mu, sigma, "
                "C, showProb, deniedCost)")
        fares = vec("fares", a[0])
        mu = vec("mu", a[1])
        sigma = vec("sigma", a[2])
        C = H["scalar"](a[3])
        n = fares.size
        if mu.size != n or sigma.size != n:
            raise EvalError(
                "emsrb: fares و mu و sigma هم‌طول‌اند، یک مؤلفه "
                "برای هر کلاس کرایه از گران‌ترین")
        if np.any(fares <= 0) or np.any(np.diff(fares) >= 0):
            raise EvalError(
                "emsrb: fares کرایهٔ کلاس‌ها به ترتیب اکیداً "
                "نزولی و مثبت است")
        if np.any(mu < 0) or mu.sum() <= 0:
            raise EvalError(
                "emsrb: mu میانگین تقاضای هر کلاس و نامنفی با "
                "مجموع مثبت است")
        if np.any(sigma < 0):
            raise EvalError(
                "emsrb: sigma انحراف معیار تقاضا و نامنفی است")
        if not np.isfinite(C) or C <= 0:
            raise EvalError("emsrb: C ظرفیت و مثبت است")
        from scipy.stats import norm, binom
        # --- Overbooking pad (authorised capacity A) ---
        A = float(C)
        exp_denied = exp_spoilage = 0.0
        if len(a) == 6:
            q = H["scalar"](a[4])
            denied = H["scalar"](a[5])
            if not np.isfinite(q) or not 0 < q <= 1:
                raise EvalError(
                    "emsrb: showProb احتمال حضور و در بازهٔ (0,1] "
                    "است")
            if not np.isfinite(denied) or denied < 0:
                raise EvalError(
                    "emsrb: deniedCost هزینهٔ رد شدن مسافر و "
                    "نامنفی است")
            fbar_all = float(fares @ mu / mu.sum())
            Ci = int(np.floor(C))
            best_A, best_val = Ci, None
            a_max = int(np.ceil(C / q)) + 100
            for cand in range(Ci, a_max + 1):
                s = np.arange(cand + 1)
                pmf = binom.pmf(s, cand, q)
                val = (fbar_all * float(np.minimum(s, C) @ pmf)
                       - denied
                       * float(np.maximum(s - C, 0) @ pmf))
                if best_val is None or val > best_val + 1e-12:
                    best_A, best_val = cand, val
            A = float(best_A)
            s = np.arange(best_A + 1)
            pmf = binom.pmf(s, best_A, q)
            exp_denied = float(np.maximum(s - C, 0) @ pmf)
            exp_spoilage = float(np.maximum(C - s, 0) @ pmf)
        # --- EMSR-b protection levels ---
        protect = np.zeros(max(n - 1, 0))
        for j in range(n - 1):
            agg_mu = mu[:j + 1].sum()
            agg_sd = np.sqrt((sigma[:j + 1] ** 2).sum())
            fbar = float(fares[:j + 1] @ mu[:j + 1] / agg_mu) \
                if agg_mu > 0 else fares[j]
            ratio = fares[j + 1] / fbar
            if agg_sd == 0:
                y = agg_mu
            else:
                y = agg_mu + agg_sd * norm.ppf(1 - ratio)
            protect[j] = min(max(y, 0.0), A)
        protect = np.maximum.accumulate(protect) \
            if protect.size else protect
        limits = np.concatenate([[A], A - protect])
        limits = np.maximum(limits, 0.0)
        info = H["StructArray"](
            ["authorized", "expDenied", "expSpoilage",
             "weightedFare"],
            [[{"authorized": np.array([[A]]),
               "expDenied": np.array([[float(exp_denied)]]),
               "expSpoilage": np.array([[float(exp_spoilage)]]),
               "weightedFare": np.array(
                   [[float(fares @ mu / mu.sum())]])}]])
        return H["multi_out"](
            it, [protect.reshape(1, -1), limits.reshape(1, -1),
                 info])

    help_text = (
        "[protect, limits, info] = emsrb(fares, mu, sigma, C, "
        "showProb, deniedCost)\n"
        "مدیریت درآمد با حفاظت EMSR-b بلوبابا: fares کرایهٔ "
        "کلاس‌ها به ترتیب نزولی، mu و sigma میانگین و انحراف "
        "معیار تقاضای نرمال هر کلاس و C ظرفیت است. سطح حفاظت "
        "protect(j) صندلی‌هایی است که برای کلاس‌های 1 تا j "
        "به‌صورت تجمیعی در برابر کلاس j+1 نگه داشته می‌شود: با "
        "کرایهٔ وزن‌دار با تقاضا fbar و تقاضای تجمیعی نرمال، "
        "P(D>y)=fares(j+1)/fbar قاعدهٔ لیتل‌وود روی تجمیع است و "
        "همین EMSR-b را از حفاظت‌های زوجی EMSR-a جدا می‌کند. "
        "limits(j) حد رزرو تودرتوی کلاس j است. با دو ورودی "
        "اختیاری showProb (احتمال حضور) و deniedCost (هزینهٔ رد "
        "شدن)، ظرفیت مجاز بیش‌فروشی A بزرگ‌تر یا مساوی C نیز "
        "بهینه می‌شود: A ارزش مورد انتظار صندلی پرشده با کرایهٔ "
        "میانگین وزن‌دار منهای هزینهٔ ردشده‌ها را با توزیع "
        "دوجمله‌ای دقیق بیشینه می‌کند و حدهای رزرو روی A بسته "
        "می‌شوند؛ info.authorized همان A و info.expDenied و "
        "info.expSpoilage ردشده و صندلی خالی مورد انتظار در "
        "رزرو کامل است. خروجی تکی همان protect است.\n"
        "مثال: [protect, limits, info] = emsrb([100 40], "
        "[20 50], [5 10], 50, 0.9, 150)")
    return {"emsrb": (emsrb, help_text, (-1, 3),
                       "جعبه‌ابزار مهندسی صنایع")}
