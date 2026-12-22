"""Phase 797: Solow growth model.

[path, stats] = solow(s, alpha, delta, n, g, k0, T)
    Capital per effective worker: k' = (s k^alpha + (1-delta) k)
    / ((1+n)(1+g)).  path is (T+1) x 3 [k y c] for t = 0..T.
    stats: steady state kstar/ystar/cstar, the golden-rule saving
    rate (= alpha), golden-rule capital and maximal steady
    consumption, and the approximate half-life of convergence
    ln2/((1-alpha)(delta+n+g)).  Arguments optional from the right;
    defaults s=.2, alpha=1/3, delta=.05, n=.01, g=.02, k0=1, T=100.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def solow(it, a):
        if len(a) > 7:
            raise EvalError("solow حداکثر هفت ورودی می‌خواهد: "
                            "[path, stats] = solow(s, alpha, delta, "
                            "n, g, k0, T)")
        vals = [0.2, 1.0 / 3.0, 0.05, 0.01, 0.02, 1.0, 100]
        for i, v in enumerate(a):
            vals[i] = float(H["scalar"](v))
        s, alpha, delta, n, g, k0, T = vals
        if not 0 < s < 1:
            raise EvalError("solow: s نرخ پس‌انداز و میان صفر و یک است")
        if not 0 < alpha < 1:
            raise EvalError("solow: alpha سهم سرمایه و میان صفر و یک "
                            "است")
        if not 0 <= delta <= 1:
            raise EvalError("solow: delta نرخ استهلاک و در [0,1] است")
        if not n > -1 or not g > -1:
            raise EvalError("solow: n و g باید از ‎-1 بزرگ‌تر باشند")
        if not k0 > 0:
            raise EvalError("solow: k0 سرمایهٔ آغازین و مثبت است")
        if T != int(T) or not 1 <= T <= 10000:
            raise EvalError("solow: T شمار دوره‌ها و عدد صحیح میان ۱ "
                            "و ۱۰۰۰۰ است")
        T = int(T)
        break_even = (1 + n) * (1 + g) - (1 - delta)
        if break_even <= 0:
            raise EvalError("solow: با این پارامترها حالت پایای متناهی "
                            "وجود ندارد (استهلاک مؤثر نامثبت است)")
        kstar = (s / break_even) ** (1.0 / (1.0 - alpha))
        ystar = kstar ** alpha
        cstar = (1 - s) * ystar
        k_gold = (alpha / break_even) ** (1.0 / (1.0 - alpha))
        c_gold = k_gold ** alpha - break_even * k_gold
        lam = (1 - alpha) * (delta + n + g)
        halflife = np.log(2) / lam if lam > 0 else np.inf
        path = np.empty((T + 1, 3))
        k_t = k0
        for t in range(T + 1):
            y_t = k_t ** alpha
            path[t] = [k_t, y_t, (1 - s) * y_t]
            k_t = (s * y_t + (1 - delta) * k_t) / ((1 + n) * (1 + g))
        stats = StructArray(
            ["kstar", "ystar", "cstar", "sgolden", "kgolden",
             "cgolden", "halflife"],
            [[{"kstar": np.array([[kstar]]),
               "ystar": np.array([[ystar]]),
               "cstar": np.array([[cstar]]),
               "sgolden": np.array([[alpha]]),
               "kgolden": np.array([[k_gold]]),
               "cgolden": np.array([[c_gold]]),
               "halflife": np.array([[halflife]])}]])
        return multi_out(it, [path, stats])

    return {
        "solow": (solow,
                  "[path, stats] = solow(s, alpha, delta, n, g, k0, T)\n"
                  "مدل رشد سولو: سرمایه به ازای کارگر مؤثر از "
                  "k'=(s*k^alpha+(1-delta)*k)/((1+n)(1+g)) پیروی "
                  "می‌کند و path ماتریس (T+1)×3 از [k y c] در "
                  "t=0..T است. stats حالت پایا، نرخ پس‌انداز قاعدهٔ "
                  "طلایی (برابر alpha) و سرمایه و مصرف طلایی و "
                  "نیمه‌عمر تقریبی همگرایی را دارد. ورودی‌ها از راست "
                  "اختیاری‌اند؛ پیش‌فرض‌ها s=0.2 و alpha=1/3 و "
                  "delta=0.05 و n=0.01 و g=0.02 و k0=1 و T=100.\n"
                  "مثال: [path, stats] = solow(0.2, 1/3, 0.05, 0.01, "
                  "0.02, 1, 50)",
                  (7, 2), "مالی و اقتصادسنجی"),
    }
