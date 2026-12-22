"""Phase 319: echelon fair-share allocation of warehouse stock.

echelon (phase 225) sizes base-stock levels in a serial chain;
this is the divergent counterpart: a warehouse holds Q units
(echelon stock) to split among retailers whose lead-time demand
is Normal(mu_i, sigma_i^2), with shortage cost p_i and holding
cost h_i per unit.  The allocation minimises

    sum_i [ p_i E(D_i - x_i)+ + h_i E(x_i - D_i)+ ]
    s.t. sum_i x_i <= Q, x_i >= 0,

a convex problem solved exactly by its KKT conditions: at the
optimum every retailer receiving stock has the same marginal
value lambda, where for z_i = (x_i - mu_i)/sigma_i

    -p_i (1 - Phi(z_i)) + h_i Phi(z_i) + lambda = 0,

i.e. Phi(z_i) = (p_i - lambda)/(p_i + h_i).  lambda >= 0 is
found by bisection so the allocations sum to Q (lambda = 0 and
stock left over when Q exceeds the unconstrained newsvendor
total).  Identical retailers split equally and equalise their
in-stock probability: the classical fair-share property.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"fairshare: {name} باید بردار عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"fairshare: {name} باید بردار عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"fairshare: {name} بردار ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"fairshare: {name} مقدار نامتناهی یا NaN دارد")
        return a.ravel()

    def fairshare(it, a):
        if len(a) != 5:
            raise EvalError(
                "fairshare پنج ورودی می‌خواهد: [x, cost, info] = "
                "fairshare(mu, sigma, p, h, Q)")
        from scipy.stats import norm
        mu = vec("mu", a[0])
        sigma = vec("sigma", a[1])
        n = mu.size
        if sigma.size != n:
            raise EvalError(
                "fairshare: mu و sigma هم‌طول‌اند، یک مؤلفه برای "
                "هر خرده‌فروش")
        p = vec("p", a[2])
        h = vec("h", a[3])
        if p.size == 1:
            p = np.full(n, p[0])
        if h.size == 1:
            h = np.full(n, h[0])
        if p.size != n or h.size != n:
            raise EvalError(
                "fairshare: p و h اسکالر یا هم‌طول mu هستند")
        Q = H["scalar"](a[4])
        if np.any(mu < 0):
            raise EvalError("fairshare: mu میانگین تقاضا و نامنفی است")
        if np.any(sigma < 0):
            raise EvalError(
                "fairshare: sigma انحراف معیار تقاضا و نامنفی است")
        if np.any(p <= 0):
            raise EvalError(
                "fairshare: p هزینهٔ کمبود هر واحد و مثبت است")
        if np.any(h < 0):
            raise EvalError(
                "fairshare: h هزینهٔ نگهداری هر واحد و نامنفی است")
        if not np.isfinite(Q) or Q < 0:
            raise EvalError(
                "fairshare: Q موجودی اکلونی انبار و نامنفی است")

        def alloc(lam):
            # Phi(z_i) = (p_i - lam)/(p_i + h_i), clipped; x >= 0.
            frac = np.clip((p - lam) / (p + h), 1e-12, 1 - 1e-12)
            x = mu + sigma * norm.ppf(frac)
            # Zero-sigma retailers: take mu while lam < p_i.
            x = np.where(sigma == 0,
                         np.where(lam < p, mu, 0.0), x)
            return np.maximum(x, 0.0)

        x_free = alloc(0.0)
        if x_free.sum() <= Q:
            lam, x = 0.0, x_free
        else:
            lo, hi = 0.0, float(p.max())
            # alloc(hi) may still exceed Q only via zero-sigma
            # ties; widen hi until it does not.
            while alloc(hi).sum() > Q and hi < 1e15:
                hi = hi * 2 + 1
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if alloc(mid).sum() > Q:
                    lo = mid
                else:
                    hi = mid
            lam = 0.5 * (lo + hi)
            x = alloc(lam)
            # Trim any bisection residue proportionally.
            excess = x.sum() - Q
            if excess > 0 and x.sum() > 0:
                x = x * (Q / x.sum())
        z = np.where(sigma > 0, (x - mu) / np.maximum(sigma, 1e-300),
                     np.where(x >= mu, 8.0, -8.0))
        shortage = sigma * (norm.pdf(z) - z * (1 - norm.cdf(z)))
        shortage = np.where(sigma == 0, np.maximum(mu - x, 0),
                            shortage)
        on_hand = sigma * (norm.pdf(z) + z * norm.cdf(z))
        on_hand = np.where(sigma == 0, np.maximum(x - mu, 0), on_hand)
        cost = float(p @ shortage + h @ on_hand)
        info = H["StructArray"](
            ["expShortage", "expOnHand", "serviceLevel", "fillRate",
             "lambda", "leftover"],
            [[{"expShortage": shortage.reshape(1, -1),
               "expOnHand": on_hand.reshape(1, -1),
               "serviceLevel": norm.cdf(z).reshape(1, -1),
               "fillRate": np.where(
                   mu > 0, 1 - shortage / np.maximum(mu, 1e-300),
                   1.0).reshape(1, -1),
               "lambda": np.array([[lam]]),
               "leftover": np.array([[float(Q - x.sum())]])}]])
        return H["multi_out"](
            it, [x.reshape(1, -1), np.array([[cost]]), info])

    help_text = (
        "[x, cost, info] = fairshare(mu, sigma, p, h, Q)\n"
        "تخصیص سهم عادلانهٔ موجودی اکلونی انبار میان خرده‌فروشان: "
        "تقاضای زمان تأمین خرده‌فروش i نرمال با میانگین mu(i) و "
        "انحراف sigma(i) است، p(i) هزینهٔ کمبود و h(i) هزینهٔ "
        "نگهداری هر واحد (اسکالر یا بردار) و Q موجودی انبار برای "
        "تقسیم است. تخصیص x مجموع هزینهٔ مورد انتظار کمبود و "
        "نگهداری همهٔ خرده‌فروشان را با قید مجموع x حداکثر Q کمینه "
        "می‌کند؛ مسئله محدب است و دقیق با شرایط KKT حل می‌شود: در "
        "بهینه ارزش حاشیه‌ای هر واحد برای همهٔ گیرندگان برابر "
        "lambda است و Phi(z(i))=(p(i)-lambda)/(p(i)+h(i))، پس "
        "خرده‌فروشان همسان سهم برابر و احتمال موجودی برابر "
        "می‌گیرند. اگر Q از مجموع بهینهٔ بی‌قید روزنامه‌فروش بیشتر "
        "باشد lambda صفر و مازاد در info.leftover می‌ماند. info "
        "کمبود و موجودی مورد انتظار، سطح خدمت و نرخ پرشدن هر "
        "خرده‌فروش را دارد. خروجی تکی همان x است.\n"
        "مثال: [x, cost, info] = fairshare([10 10 20], [2 2 5], "
        "9, 1, 38)")
    return {"fairshare": (fairshare, help_text, (5, 3),
                           "جعبه‌ابزار مهندسی صنایع")}
