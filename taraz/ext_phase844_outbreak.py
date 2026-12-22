"""Phase 844: farrington + wastewater -- outbreak surveillance.

farrington: simplified Farrington aberration detection.  For
each day, the baseline is the preceding `window` days ending
`guard` days earlier (the guard band keeps an ongoing outbreak
out of its own baseline); quasi-Poisson threshold
mu + z_{1-alpha} sqrt(phi * mu * (1 + 1/n)), phi = max(1, var/mu).

wastewater: viral load per 100k population from concentration
and flow, log-linear trend/doubling time, and a prevalence
estimate when a per-person shedding rate is supplied.
"""
import math

from scipy.stats import norm


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name, fn):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"{fn}: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"{fn}: {name} بردار ناتهی متناهی "
                            "است")
        return arr.ravel()

    def sc(v, name, fn):
        try:
            x = float(H["scalar"](v))
        except Exception:
            raise EvalError(f"{fn}: {name} اسکالر عددی است") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"{fn}: {name} متناهی است")
        return x

    # ------------------------------------------------ farrington
    def farrington(it, a):
        if not 1 <= len(a) <= 4:
            raise EvalError("farrington یک تا چهار ورودی می‌خواهد: "
                            "[alarms, info] = farrington(counts, "
                            "window, guard, alpha)")
        counts = vec(a[0], "counts", "farrington")
        window = sc(a[1], "window", "farrington") \
            if len(a) >= 2 else 56.0
        guard = sc(a[2], "guard", "farrington") \
            if len(a) >= 3 else 7.0
        alpha = sc(a[3], "alpha", "farrington") \
            if len(a) == 4 else 0.01
        if np.any(counts < 0):
            raise EvalError("farrington: counts شمار روزانهٔ "
                            "نامنفی است")
        if window != int(window) or window < 7:
            raise EvalError("farrington: window طول پنجرهٔ مرجع "
                            "عدد صحیح دست‌کم 7 است")
        if guard != int(guard) or guard < 0:
            raise EvalError("farrington: guard نوار نگهبان عدد "
                            "صحیح نامنفی است")
        if not 0 < alpha < 0.5:
            raise EvalError("farrington: alpha سطح هشدار میان 0 "
                            "و 0.5 است")
        window = int(window)
        guard = int(guard)
        n = len(counts)
        if n <= window + guard:
            raise EvalError("farrington: سری برای این پنجره و "
                            "نگهبان کوتاه است")
        z = norm.ppf(1 - alpha)
        expected = np.full(n, np.nan)
        threshold = np.full(n, np.nan)
        alarms = np.zeros(n)
        for t in range(window + guard, n):
            base = counts[t - guard - window:t - guard]
            mu = float(base.mean())
            phi = max(1.0, float(base.var(ddof=1)) / mu) \
                if mu > 0 else 1.0
            expected[t] = mu
            threshold[t] = mu + z * math.sqrt(
                phi * mu * (1 + 1 / window)) if mu > 0 else 0.0
            alarms[t] = 1.0 if counts[t] > threshold[t] else 0.0
        fields = ["expected", "threshold", "alarmDays",
                  "alarmCount"]
        row = {
            "expected": np.array([expected]),
            "threshold": np.array([threshold]),
            "alarmDays": np.array(
                [[int(t) + 1 for t in range(n) if alarms[t]]],
                dtype=float) if alarms.any()
            else np.zeros((1, 0)),
            "alarmCount": num(alarms.sum()),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([alarms]), info])

    # ------------------------------------------------ wastewater
    def wastewater(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError("wastewater سه یا چهار ورودی می‌خواهد: "
                            "[per100k, info] = wastewater(conc, "
                            "flow, population, shedding)")
        conc = vec(a[0], "conc", "wastewater")
        try:
            flow = np.asarray(H["as_array"](a[1]), dtype=float)
        except Exception:
            raise EvalError("wastewater: flow عددی است") from None
        if flow.size == 1:
            flow = np.full(len(conc), float(flow.ravel()[0]))
        elif min(flow.shape) == 1 and flow.size == len(conc) \
                and np.all(np.isfinite(flow)):
            flow = flow.ravel()
        else:
            raise EvalError("wastewater: flow یا اسکالر است یا "
                            "بردار هم‌طول conc")
        population = sc(a[2], "population", "wastewater")
        shedding = sc(a[3], "shedding", "wastewater") \
            if len(a) == 4 else 0.0
        if np.any(conc < 0) or np.any(flow <= 0):
            raise EvalError("wastewater: conc غلظت نامنفی و flow "
                            "دبی مثبت است")
        if population <= 0:
            raise EvalError("wastewater: population جمعیت تحت "
                            "پوشش مثبت است")
        if shedding < 0:
            raise EvalError("wastewater: shedding نرخ دفع ویروس "
                            "هر فرد نامنفی است")
        load = conc * flow
        per100k = load / population * 1e5
        pos = per100k > 0
        if pos.sum() >= 2:
            tt = np.arange(len(conc), dtype=float)[pos]
            slope, _ = np.polyfit(tt, np.log(per100k[pos]), 1)
        else:
            slope = 0.0
        prevalence = load / (population * shedding) \
            if shedding > 0 else np.zeros(0)
        fields = ["totalLoad", "growthRate", "doublingTime",
                  "latest", "meanLast7", "prevalence"]
        row = {
            "totalLoad": np.array([load]),
            "growthRate": num(slope),
            "doublingTime": num(math.log(2) / slope)
            if slope > 0 else num(float("inf")),
            "latest": num(per100k[-1]),
            "meanLast7": num(per100k[-7:].mean()),
            "prevalence": np.array([prevalence])
            if shedding > 0 else np.zeros((1, 0)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([per100k]), info])

    return {
        "farrington": (
            farrington,
            "[alarms, info] = farrington(counts, window, guard, "
            "alpha)\n"
            "کشف طغیان به روش فارینگتون ساده‌شده: برای هر روز، "
            "خط پایه میانگین window روز پیشین است که guard روز "
            "پیش از آن روز پایان می‌یابد تا طغیان جاری وارد خط "
            "پایهٔ خودش نشود؛ آستانه با واریانس شبه‌پواسون و سطح "
            "alpha (پیش‌فرض window=56 و guard=7 و alpha=0.01) "
            "ساخته می‌شود و alarms بردار صفر و یک هشدار هر روز "
            "است. info مقدار مورد انتظار، آستانه و روزهای هشدار "
            "(یک‌مبنا) را می‌دهد؛ روزهای آغازین NaN می‌گیرند.\n"
            "مثال: [alarms, info] = farrington([10 11 9 10 12 10 "
            "11 9 10 11 10 12 10 11 9 10 11 10 12 10 11 9 10 11 "
            "10 12 10 11 9 10 35], 21, 3, 0.01)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
        "wastewater": (
            wastewater,
            "[per100k, info] = wastewater(conc, flow, population, "
            "shedding)\n"
            "اپیدمیولوژی فاضلاب: بار ویروسی روزانه conc*flow "
            "(غلظت در دبی) به‌ازای هر صد هزار نفر جمعیت تحت پوشش "
            "برگردانده می‌شود؛ flow اسکالر یا بردار هم‌طول conc "
            "است. info بار کل، نرخ رشد لگاریتمی و زمان "
            "دوبرابرشدن، میانگین هفت روز پایانی و ــ اگر shedding "
            "نرخ دفع ویروس هر فرد داده شود ــ برآورد شیوع "
            "load/(population*shedding) را می‌دهد.\n"
            "مثال: [per100k, info] = wastewater([100 120 150 190 "
            "240 300 380], 5000000, 200000, 100000000)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
