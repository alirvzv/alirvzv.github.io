"""Phase 225: serial multi-echelon base-stock inventory.

Stage 1 is the retailer, stage N the most upstream stage. Demand
per period is Normal(mu, sigma^2), stage i has lead time L(i) and
echelon (incremental) holding rate h(i); shortage at the retailer
costs p per unit per period. Echelon base-stock levels follow the
Clark-Scarf structure S(i) = mu*Lambda(i) + z*sigma*sqrt(Lambda(i))
with cumulative lead time Lambda(i) = L(1)+...+L(i) and one common
safety factor z. The expected cost rate

    sum_i h(i) * E[(S(i) - D_i)+] + p * E[(D_1 - S(1))+],
    D_i ~ Normal(mu*Lambda(i), sigma^2*Lambda(i)),

is convex in z and is minimised numerically (Brent), so the single
-stage case reproduces the newsvendor critical fractile exactly.
This is the standard echelon approximation, not the exact
Clark-Scarf dynamic program; the help text says so."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"echelon: {name} باید بردار عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"echelon: {name} باید بردار عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"echelon: {name} بردار ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"echelon: {name} مقدار نامتناهی یا NaN دارد")
        return a.ravel()

    def echelon(it, a):
        if len(a) != 5:
            raise EvalError(
                "echelon پنج ورودی می‌خواهد: [S, cost, info] = "
                "echelon(mu, sigma, L, h, p)")
        from scipy.optimize import minimize_scalar
        from scipy.stats import norm
        mu = H["scalar"](a[0]); sigma = H["scalar"](a[1])
        p = H["scalar"](a[4])
        L = vec("L", a[2]); h = vec("h", a[3])
        if L.size != h.size:
            raise EvalError(
                "echelon: L و h باید هم‌طول باشند، یک مؤلفه برای "
                "هر سطح (سطح 1 خرده‌فروش)")
        if not np.isfinite(mu) or mu < 0:
            raise EvalError("echelon: mu میانگین تقاضا و نامنفی است")
        if not np.isfinite(sigma) or sigma < 0:
            raise EvalError(
                "echelon: sigma انحراف معیار تقاضا و نامنفی است")
        if np.any(L < 0):
            raise EvalError("echelon: زمان تأمین منفی نمی‌شود")
        if np.any(h < 0) or h.sum() <= 0:
            raise EvalError(
                "echelon: نرخ نگهداری اکلونی h نامنفی و مجموعش "
                "مثبت است")
        if not np.isfinite(p) or p <= 0:
            raise EvalError(
                "echelon: p هزینهٔ کمبود هر واحد و مثبت است")
        lam = np.cumsum(L)              # cumulative lead times
        sd = sigma * np.sqrt(lam)       # echelon demand s.d.

        def expected(z):
            # E[(S-D)+] = sd*(phi(z)+z*Phi(z)) with the SAME z at
            # every echelon by construction of S.
            on_hand = sd * (norm.pdf(z) + z * norm.cdf(z))
            shortage = sd[0] * (norm.pdf(z)
                                - z * (1 - norm.cdf(z)))
            return float(h @ on_hand + p * shortage), on_hand, shortage

        if sigma == 0 or lam[0] == 0:
            z = 0.0     # deterministic retailer demand: no safety
            # stock is needed at stage 1; upstream safety stock
            # only adds holding cost, so z = 0 is optimal.
            if sigma > 0 and lam[-1] > 0:
                # L(1)=0 but upstream lead times positive: shortage
                # is impossible, holding grows with z, optimum is
                # the smallest z; report z=0 levels (S = mu*Lambda)
                # as the documented convention.
                pass
        else:
            r = minimize_scalar(lambda zz: expected(zz)[0],
                                bounds=(-6.0, 10.0), method="bounded",
                                options={"xatol": 1e-10})
            z = float(r.x)
        cost, on_hand, shortage = expected(z)
        S = mu * lam + z * sd
        local = np.diff(np.concatenate([[0.0], S]))
        info = H["StructArray"](
            ["z", "local", "safety", "cumLead", "expShortage",
             "expOnHand", "fillRate"],
            [[{"z": np.array([[z]]),
               "local": local.reshape(1, -1),
               "safety": (z * sd).reshape(1, -1),
               "cumLead": lam.reshape(1, -1),
               "expShortage": np.array([[float(shortage)]]),
               "expOnHand": on_hand.reshape(1, -1),
               "fillRate": np.array([[
                   min(1.0, max(0.0, 1.0 - float(shortage) / mu))
                   if mu > 0 else 1.0]])}]])
        return H["multi_out"](it, [S.reshape(1, -1),
                                   np.array([[cost]]), info])

    help_text = (
        "[S, cost, info] = echelon(mu, sigma, L, h, p)\n"
        "موجودی پایهٔ چندسطحی زنجیرهٔ سریالی با ساختار اکلونی "
        "کلارک-اسکارف: سطح 1 خرده‌فروش و سطح آخر بالادست‌ترین است؛ "
        "تقاضای هر دوره نرمال با میانگین mu و انحراف sigma، L(i) "
        "زمان تأمین سطح i، h(i) نرخ نگهداری اکلونی (افزایشی) آن و p "
        "هزینهٔ کمبود هر واحد در خرده‌فروش است. سطح پایهٔ اکلونی "
        "S(i)=mu*Lambda(i)+z*sigma*sqrt(Lambda(i)) با زمان تأمین "
        "تجمعی Lambda و ضریب ایمنی مشترک z است و z هزینهٔ مورد "
        "انتظار نگهداری همهٔ سطوح به‌علاوهٔ کمبود خرده‌فروش را "
        "کمینه می‌کند؛ تک‌سطحه‌اش دقیقاً کسر بحرانی روزنامه‌فروش "
        "است. این تقریب اکلونی استاندارد است، نه برنامه‌ریزی پویای "
        "دقیق کلارک-اسکارف. info ضریب z، سطح پایهٔ محلی هر سطح، "
        "موجودی ایمنی، کمبود مورد انتظار و نرخ پرشدن را دارد. "
        "خروجی تکی همان S است.\n"
        "مثال: [S, cost, info] = echelon(10, 2, [1 2 3], "
        "[1 0.5 0.2], 9)")
    return {"echelon": (echelon, help_text, (5, 3),
                        "جعبه‌ابزار مهندسی صنایع")}
