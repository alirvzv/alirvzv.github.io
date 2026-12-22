"""Phase 833: r0est -- reproduction number from incidence.

Renewal equation (Cori et al.): Rt over a sliding window is the
ratio of cases in the window to their total infectiousness
Lambda_t = sum_s I_{t-s} w_s, w the serial-interval pmf over
lags 1..L.  Also fits the exponential growth rate r by
log-linear regression and converts it with the Euler-Lotka
equation R = 1 / sum_s w_s exp(-r s).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"r0est: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"r0est: {name} بردار ناتهی متناهی "
                            "است")
        return arr.ravel()

    def r0est(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError("r0est دو یا سه ورودی می‌خواهد: "
                            "[Rt, info] = r0est(incidence, "
                            "serialInterval, window)")
        inc = vec(a[0], "incidence")
        w = vec(a[1], "serialInterval")
        window = 7
        if len(a) == 3:
            try:
                window = float(H["scalar"](a[2]))
            except Exception:
                raise EvalError("r0est: window اسکالر است") \
                    from None
            if window != int(window) or window < 1:
                raise EvalError("r0est: window عدد صحیح مثبت است")
            window = int(window)
        if np.any(inc < 0):
            raise EvalError("r0est: incidence شمار موارد نامنفی "
                            "است")
        if np.any(w < 0) or w.sum() <= 0:
            raise EvalError("r0est: serialInterval توزیع نامنفی "
                            "با مجموع مثبت است (عضو s احتمال "
                            "فاصلهٔ سریال s روز است)")
        if len(inc) < len(w) + window:
            raise EvalError("r0est: سری incidence برای این "
                            "فاصلهٔ سریال و پنجره کوتاه است")
        w = w / w.sum()
        n = len(inc)
        lam = np.zeros(n)
        for t in range(n):
            total = 0.0
            for s in range(1, len(w) + 1):
                if t - s >= 0:
                    total += inc[t - s] * w[s - 1]
            lam[t] = total
        rt = np.full(n, np.nan)
        for t in range(n):
            lo = t - window + 1
            if lo < len(w):
                continue
            denom = lam[lo:t + 1].sum()
            if denom > 0:
                rt[t] = inc[lo:t + 1].sum() / denom
        defined = rt[np.isfinite(rt)]
        if defined.size == 0:
            raise EvalError("r0est: هیچ پنجره‌ای عفونت‌زایی مثبت "
                            "ندارد؛ Rt تعریف نمی‌شود")
        pos = inc > 0
        if pos.sum() >= 2:
            tt = np.arange(n, dtype=float)[pos]
            yy = np.log(inc[pos])
            slope, _ = np.polyfit(tt, yy, 1)
        else:
            slope = 0.0
        lags = np.arange(1, len(w) + 1, dtype=float)
        r_growth = 1.0 / float(np.sum(w * np.exp(-slope * lags)))
        fields = ["latestRt", "meanRt", "growthRate",
                  "doublingTime", "rFromGrowth", "meanSerial",
                  "window"]
        row = {
            "latestRt": num(defined[-1]),
            "meanRt": num(defined.mean()),
            "growthRate": num(slope),
            "doublingTime": num(math.log(2) / slope)
            if slope > 0 else num(float("inf")),
            "rFromGrowth": num(r_growth),
            "meanSerial": num(float(np.sum(w * lags))),
            "window": num(window),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([rt]), info])

    return {
        "r0est": (
            r0est,
            "[Rt, info] = r0est(incidence, serialInterval, "
            "window)\n"
            "برآورد عدد بازتولید لحظه‌ای از سری موارد روزانه با "
            "معادلهٔ تجدید (روش کوری): Rt در پنجرهٔ لغزان "
            "(پیش‌فرض ۷ روز) نسبت موارد پنجره به عفونت‌زایی کل "
            "آن‌هاست و serialInterval توزیع فاصلهٔ سریال است که "
            "عضو s آن احتمال فاصلهٔ s روز را می‌دهد و خودکار "
            "نرمال می‌شود. روزهای آغازین که پنجره کامل نیست "
            "NaN می‌گیرند. info آخرین Rt، نرخ رشد نمایی از "
            "رگرسیون لگاریتمی، زمان دوبرابرشدن و R از معادلهٔ "
            "اویلر–لوتکا را می‌دهد.\n"
            "مثال: [Rt, info] = r0est([3 5 8 12 19 30 47 73 114 "
            "178 278 434 677 1057], [0.1 0.3 0.35 0.2 0.05], 5)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
