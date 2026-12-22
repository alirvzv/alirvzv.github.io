"""Phase 532: all IRR roots plus MIRR (irr2).

NPV(r) = sum cf(t)/(1+r)^t is a polynomial in x = 1/(1+r); its
positive real roots are found from the companion matrix (numpy roots)
and polished by Newton steps in r, so every real IRR above -1 is
returned, not just the one near a guess.  MIRR discounts negative
flows at the finance rate and compounds positive flows at the
reinvestment rate to the final period.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"irr2: {name} باید بردار عددی حقیقی باشد")
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"irr2: {name} باید بردار ناتهی باشد")
        flat = arr.ravel()
        if not np.all(np.isfinite(flat)):
            raise EvalError(f"irr2: {name} نباید نامتناهی باشد")
        return flat

    def scalar(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size != 1:
            raise EvalError(f"irr2: {name} باید اسکالر عددی حقیقی باشد")
        x = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(x):
            raise EvalError(f"irr2: {name} نباید نامتناهی باشد")
        return x

    def irr2(it, a):
        if len(a) not in (1, 3):
            raise EvalError(
                "irr2 یک یا سه ورودی می‌خواهد: [roots, info] = "
                "irr2(cashflows [, financeRate, reinvestRate])")
        cf = vec(a[0], "cashflows (جریان‌های نقدی از دورهٔ صفر)")
        finance = scalar(a[1], "financeRate (نرخ تأمین مالی)") \
            if len(a) == 3 else 0.1
        reinvest = scalar(a[2], "reinvestRate (نرخ سرمایه‌گذاری مجدد)") \
            if len(a) == 3 else 0.1
        if finance <= -1 or reinvest <= -1:
            raise EvalError("irr2: نرخ تأمین مالی و نرخ سرمایه‌گذاری "
                            "مجدد باید بزرگ‌تر از ‎-1‎ باشند")
        if not np.any(cf > 0) or not np.any(cf < 0):
            raise EvalError("irr2: جریان نقدی باید هم مثبت و هم منفی "
                            "داشته باشد؛ وگرنه نرخ بازده داخلی و MIRR "
                            "وجود ندارد")
        n = len(cf)
        t = np.arange(n, dtype=float)

        def npv_at(r):
            return float(np.sum(cf / (1.0 + r) ** t))

        # Polynomial in x = 1/(1+r): coefficients cf(0) + cf(1)x + ...
        # Leading zeros only shift time; trailing zeros lower degree.
        poly = cf.copy()
        while len(poly) > 1 and poly[0] == 0:
            poly = poly[1:]
        while len(poly) > 1 and poly[-1] == 0:
            poly = poly[:-1]
        roots = []
        if len(poly) >= 2:
            scale = np.max(np.abs(poly))
            for x in np.roots(poly[::-1] / scale):
                if abs(x.imag) > 1e-8 * max(1.0, abs(x)):
                    continue
                if x.real <= 0:
                    continue
                r = 1.0 / x.real - 1.0
                # Newton polish in r (derivative of NPV).
                for _ in range(50):
                    disc = (1.0 + r) ** (-t)
                    f = float(np.sum(cf * disc))
                    d = float(np.sum(-t * cf * disc / (1.0 + r)))
                    if d == 0:
                        break
                    step = f / d
                    r -= step
                    if abs(step) < 1e-14 * max(1.0, abs(r)):
                        break
                if r <= -1:
                    continue
                if abs(npv_at(r)) > 1e-6 * max(1.0, np.sum(np.abs(cf))):
                    continue
                if all(abs(r - s) > 1e-9 * max(1.0, abs(r))
                       for s in roots):
                    roots.append(float(r))
        roots.sort()

        pv_neg = float(np.sum(-cf[cf < 0]
                              / (1.0 + finance) ** t[cf < 0]))
        fv_pos = float(np.sum(cf[cf > 0]
                              * (1.0 + reinvest) ** (n - 1 - t[cf > 0])))
        mirr = (fv_pos / pv_neg) ** (1.0 / (n - 1)) - 1.0 if n > 1 \
            else float("nan")
        signs = np.sign(cf[cf != 0])
        sign_changes = int(np.sum(signs[1:] * signs[:-1] < 0))
        fields = ["rootCount", "mirr", "signChanges", "npvAtRoots",
                  "isUnique", "financeRate", "reinvestRate"]
        row = {
            "rootCount": num(len(roots)),
            "mirr": num(mirr),
            "signChanges": num(sign_changes),
            "npvAtRoots": np.array([[npv_at(r) for r in roots]],
                                   dtype=float).reshape(1, -1),
            "isUnique": H["logical_scalar"](len(roots) == 1),
            "financeRate": num(finance),
            "reinvestRate": num(reinvest),
        }
        roots_arr = np.array([roots], dtype=float).reshape(1, -1)
        return multi_out(it, [roots_arr, StructArray(fields, [[row]])])

    return {"irr2": (
        irr2,
        "[roots, info] = irr2(cashflows [, financeRate, reinvestRate])\n"
        "همهٔ ریشه‌های حقیقی نرخ بازده داخلی بزرگ‌تر از ‎-1‎، صعودی: "
        "NPV چندجمله‌ای در x=1/(1+r) است و ریشه‌های مثبتش با پالایش "
        "نیوتن برگردانده می‌شود، پس جریان با چند تغییر علامت چند IRR "
        "می‌دهد و بی‌ریشه، بردار تهی. info شمار ریشه، MIRR (منفی‌ها "
        "با financeRate تنزیل و مثبت‌ها با reinvestRate تا دورهٔ آخر "
        "انباشته؛ پیش‌فرض هر دو 0.1)، شمار تغییر علامت (کران دکارت) "
        "و NPV در هر ریشه را دارد.\n"
        "مثال: [roots, info] = irr2([-100 230 -132], 0.1, 0.1)",
        (-1, 2), "مالی و اقتصادسنجی")}
