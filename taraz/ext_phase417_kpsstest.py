"""Phase 417: kpsstest - KPSS stationarity test.

H0: level (or trend) stationarity.  Statistic
eta = (sum_t S_t^2 / T^2) / s^2(l), S_t partial sums of residuals
from a regression on a constant (or constant + trend), s^2(l) the
Bartlett-kernel long-run variance with bandwidth l.  Default
bandwidth is the Schwert rule floor(4*(T/100)^(1/4)); 'Bandwidth'
overrides it.  Critical values are Kwiatkowski et al. (1992)
Table 1; the p-value interpolates them on a logit scale.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    # KPSS (1992) critical values at 10%, 5%, 2.5%, 1%.
    CV = {"level": [0.347, 0.463, 0.574, 0.739],
          "trend": [0.119, 0.146, 0.176, 0.216]}
    QUANT = [0.10, 0.05, 0.025, 0.01]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def series(name, v):
        if text_of(v) is not None:
            err(f"{name}: سری باید بردار عددی باشد، نه رشته")
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err(f"{name}: سری بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err(f"{name}: سری باید حقیقی باشد")
            arr = arr.real
        y = arr.ravel().astype(float)
        if not np.all(np.isfinite(y)):
            err(f"{name}: سری باید متناهی باشد (NaN و Inf مجاز نیست)")
        return y

    def kpsstest(it, a):
        if not a:
            err("kpsstest یک ورودی می‌خواهد: [h, p, stat, info] "
                "= kpsstest(y)")
        y = series("kpsstest", a[0])
        n = len(y)
        if n < 20:
            err("kpsstest: دست‌کم 20 مشاهده لازم است")
        if y.std() == 0:
            err("kpsstest: سری ثابت است؛ آزمون معنا ندارد")
        opts = name_value("kpsstest", list(a[1:]),
                          ["Model", "Bandwidth", "Alpha"])
        model = "level"
        if "Model" in opts:
            mv = text_of(opts["Model"])
            if mv is None or mv.strip().lower() not in CV:
                err("kpsstest: Model یکی از 'level' و 'trend' است")
            model = mv.strip().lower()
        alpha = 0.05
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err("kpsstest: Alpha عددی میان 0 و 1 است")
            if not 0 < alpha < 1:
                err("kpsstest: Alpha عددی میان 0 و 1 است")
        bw = int(math.floor(4 * (n / 100.0) ** 0.25))
        if "Bandwidth" in opts:
            try:
                bf = float(scalar(opts["Bandwidth"]))
            except EvalError:
                err("kpsstest: Bandwidth عدد صحیح نامنفی است")
            if bf != int(bf) or bf < 0 or bf >= n:
                err("kpsstest: Bandwidth عدد صحیح نامنفی و کوچک‌تر "
                    "از طول سری است")
            bw = int(bf)
        if model == "level":
            X = np.ones((n, 1))
        else:
            X = np.column_stack([np.ones(n),
                                 np.arange(1, n + 1, dtype=float)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ beta
        partial = np.cumsum(e)
        # Bartlett long-run variance.
        lrv = float(e @ e) / n
        for j in range(1, bw + 1):
            w = 1.0 - j / (bw + 1.0)
            lrv += 2.0 * w * float(e[j:] @ e[:-j]) / n
        if lrv <= 0:
            err("kpsstest: واریانس بلندمدت نامثبت شد؛ Bandwidth "
                "کوچک‌تری برگزینید")
        stat = float(partial @ partial) / (n * n * lrv)
        crits = CV[model]
        ys = np.log(np.array(QUANT) / (1 - np.array(QUANT)))
        if stat <= crits[0]:
            slope = (ys[1] - ys[0]) / (crits[1] - crits[0])
            logit = ys[0] + slope * (stat - crits[0])
        elif stat >= crits[-1]:
            slope = (ys[-1] - ys[-2]) / (crits[-1] - crits[-2])
            logit = ys[-1] + slope * (stat - crits[-1])
        else:
            logit = float(np.interp(stat, crits, ys))
        p = 1.0 / (1.0 + math.exp(-max(min(logit, 30.0), -30.0)))
        p = min(max(p, 1e-6), 0.9999)
        h = 1.0 if p < alpha else 0.0
        info = StructArray(
            ["model", "bandwidth", "longRunVar", "critVals",
             "critProbs", "nobs", "residuals", "alpha"],
            [[{"model": model, "bandwidth": num(bw),
               "longRunVar": num(lrv),
               "critVals": np.array([crits]),
               "critProbs": np.array([QUANT]),
               "nobs": num(n), "residuals": e.reshape(-1, 1),
               "alpha": num(alpha)}]])
        return multi_out(it, [num(h), num(p), num(stat), info])

    return {"kpsstest": (
        kpsstest,
        "[h, p, stat, info] = kpsstest(y, 'Model', 'level')\n"
        "آزمون مانایی KPSS: فرض صفر مانایی سطحی ('level'، پیش‌فرض) "
        "یا مانایی پیرامون روند ('trend') است و h=1 یعنی رد آن "
        "(شاهد ریشهٔ واحد) در سطح Alpha (پیش‌فرض 0.05)؛ وارونهٔ "
        "adftest خوانده می‌شود و هر دو با هم طبقه‌بندی مطمئن‌تری "
        "می‌دهند. آماره از مجموع‌های جزئی پسماندها و واریانس "
        "بلندمدت هستهٔ Bartlett ساخته می‌شود؛ Bandwidth پیش‌فرض "
        "قاعدهٔ Schwert است. مقادیر بحرانی جدول KPSS (1992) و p "
        "تقریب درون‌یابی همان چندک‌هاست.\n"
        "مثال: [h, p, stat] = kpsstest(sin((1:200)') + "
        "0.5*sin(7*(1:200)'))",
        (-1, 4), "مالی و اقتصادسنجی")}
