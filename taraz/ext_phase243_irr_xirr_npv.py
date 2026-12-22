"""Phase 243: generalized NPV, IRR and XIRR with explicit times/dates."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]

    def _vec(v, name, fname):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"{fname}: {name} باید بردار عددی حقیقی باشد")
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"{fname}: {name} باید بردار ناتهی باشد")
        flat = arr.ravel()
        if not np.all(np.isfinite(flat)):
            raise EvalError(f"{fname}: {name} نباید نامتناهی باشد")
        return flat

    def _scalar(v, name, fname):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size != 1:
            raise EvalError(f"{fname}: {name} باید اسکالر عددی حقیقی باشد")
        x = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(x):
            raise EvalError(f"{fname}: {name} نباید نامتناهی باشد")
        return x

    def _npv_at(rate, cf, times):
        return float(np.sum(cf * (1.0 + rate) ** (-times)))

    def _solve_rate(cf, times, guess, fname):
        if not np.any(cf > 0) or not np.any(cf < 0):
            raise EvalError(
                f"{fname}: جریان نقدی باید هم مثبت و هم منفی داشته باشد؛ "
                "وگرنه نرخ بازده داخلی وجود ندارد")
        if guess <= -1:
            raise EvalError(f"{fname}: حدس آغازین guess باید بزرگ‌تر از ‎-1‎ باشد")
        # Scan a dense grid in log(1+r) for sign changes, bisect each
        # bracket, and return the root nearest the guess: cash flows
        # with several sign changes can have several IRRs.
        grid = np.exp(np.linspace(np.log(1e-6), np.log(101.0), 4000)) - 1.0
        vals = np.array([_npv_at(r, cf, times) for r in grid])
        roots = []
        for i in range(len(grid) - 1):
            lo, hi = grid[i], grid[i + 1]
            flo, fhi = vals[i], vals[i + 1]
            if flo == 0.0:
                roots.append(float(lo))
                continue
            if flo * fhi > 0:
                continue
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                fm = _npv_at(mid, cf, times)
                if flo * fm <= 0:
                    hi, fhi = mid, fm
                else:
                    lo, flo = mid, fm
                if hi - lo < 1e-14:
                    break
            roots.append(0.5 * (lo + hi))
        if not roots:
            raise EvalError(
                f"{fname}: در بازهٔ نرخ ‎(-1, 100]‎ ریشه‌ای برای NPV یافت نشد")
        roots = sorted(set(round(r, 12) for r in roots))
        return float(min(roots, key=lambda r: abs(r - guess)))

    def npv_fn(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "npv دو یا سه ورودی می‌خواهد: npv(rate, cashflows [, times])")
        rate = _scalar(a[0], "rate (نرخ تنزیل)", "npv")
        cf = _vec(a[1], "cashflows (جریان‌های نقدی)", "npv")
        if rate <= -1:
            raise EvalError("npv: نرخ تنزیل rate باید بزرگ‌تر از ‎-1‎ باشد")
        if len(a) == 3:
            times = _vec(a[2], "times (زمان‌ها، سال)", "npv")
            if len(times) != len(cf):
                raise EvalError(
                    "npv: شمار times باید با شمار cashflows برابر باشد")
            if np.any(times < 0):
                raise EvalError("npv: زمان‌ها نمی‌توانند منفی باشند")
        else:
            times = np.arange(len(cf), dtype=float)
        return np.array([[_npv_at(rate, cf, times)]])

    def irr_fn(it, a):
        if len(a) not in (1, 2):
            raise EvalError("irr یک یا دو ورودی می‌خواهد: irr(cashflows [, guess])")
        cf = _vec(a[0], "cashflows (جریان‌های نقدی)", "irr")
        if len(cf) < 2:
            raise EvalError("irr: دست‌کم دو جریان نقدی لازم است")
        guess = _scalar(a[1], "guess (حدس آغازین)", "irr") if len(a) == 2 else 0.1
        times = np.arange(len(cf), dtype=float)
        return np.array([[_solve_rate(cf, times, guess, "irr")]])

    def xirr_fn(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "xirr دو یا سه ورودی می‌خواهد: xirr(cashflows, dates [, guess])")
        cf = _vec(a[0], "cashflows (جریان‌های نقدی)", "xirr")
        dates = _vec(a[1], "dates (تاریخ‌ها، شمارهٔ روز)", "xirr")
        if len(cf) != len(dates):
            raise EvalError(
                "xirr: شمار dates باید با شمار cashflows برابر باشد")
        if len(cf) < 2:
            raise EvalError("xirr: دست‌کم دو جریان نقدی لازم است")
        if np.any(np.diff(dates) < 0) or dates[-1] <= dates[0]:
            raise EvalError(
                "xirr: تاریخ‌ها باید صعودی باشند و آخرین از نخستین بزرگ‌تر")
        guess = _scalar(a[2], "guess (حدس آغازین)", "xirr") if len(a) == 3 else 0.1
        times = (dates - dates[0]) / 365.0
        return np.array([[_solve_rate(cf, times, guess, "xirr")]])

    return {
        "npv": (npv_fn,
                "v = npv(rate, cashflows [, times])\n"
                "ارزش فعلی خالص: مجموع cashflows(k)/(1+rate)^times(k). "
                "بی‌زمان، دوره‌ها 0،1،2،… فرض می‌شوند (نخستین جریان در "
                "زمان صفر) تا با irr سازگار باشد؛ با times زمان هر جریان "
                "بر حسب سال داده می‌شود.\n"
                "مثال: v = npv(0.1, [-100 60 60])",
                (-1, 1), "مالی و اقتصادسنجی"),
        "irr": (irr_fn,
                "r = irr(cashflows [, guess])\n"
                "نرخ بازده داخلی جریان‌های دوره‌ای (دورهٔ نخست در زمان "
                "صفر): نرخی که npv آن صفر است. اگر چند ریشه باشد، "
                "نزدیک‌ترین به guess (پیش‌فرض 0.1) برمی‌گردد.\n"
                "مثال: r = irr([-100 60 60])",
                (-1, 1), "مالی و اقتصادسنجی"),
        "xirr": (xirr_fn,
                 "r = xirr(cashflows, dates [, guess])\n"
                 "نرخ بازده داخلی سالانه با تاریخ‌های واقعی؛ dates "
                 "شمارهٔ روز (مانند datenum) و مبنای سال 365 روز است. "
                 "اگر چند ریشه باشد، نزدیک‌ترین به guess برمی‌گردد.\n"
                 "مثال: r = xirr([-100 110], [0 365])",
                 (-1, 1), "مالی و اقتصادسنجی"),
    }
