"""Phase 217: kstest and kstest2 (Kolmogorov-Smirnov tests)."""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    logical_scalar = H["logical_scalar"]

    def err(msg):
        raise EvalError(msg)

    def sample(name, v, what="نمونه"):
        if text_of(v) is not None:
            err(f"{name}: {what} بردار عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0 or min(a.shape) != 1:
            err(f"{name}: {what} بردار ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        a = np.sort(a.ravel().astype(float))
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def alpha_of(name, opts):
        alpha = 0.05
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err(f"{name}: Alpha عددی میان 0 و 1 است")
            if not 0 < alpha < 1:
                err(f"{name}: Alpha میان 0 و 1 است")
        return alpha

    def ks_pvalue(d, n):
        """Two-sided KS p-value, Marsaglia-Tsang-Wang / Stephens
        finite-sample correction as in scipy's kstwo."""
        from scipy.stats import kstwo
        return float(kstwo.sf(d, n))

    def ks_critical(alpha, n):
        from scipy.stats import kstwo
        return float(kstwo.ppf(1 - alpha, n))

    def cdf_function(name, spec, params):
        """Return F(x) for a named distribution."""
        from scipy import special
        if spec == "norm":
            if len(params) == 0:
                mu, sigma = 0.0, 1.0
            elif len(params) == 2:
                mu, sigma = params
            else:
                err("kstest: توزیع 'norm' پارامتر mu و sigma "
                    "می‌خواهد: kstest(x, 'CDF', 'norm', mu, sigma)")
            if sigma <= 0:
                err("kstest: sigma مثبت است")
            return lambda x: special.ndtr((x - mu) / sigma)
        if spec == "exp":
            if len(params) != 1:
                err("kstest: توزیع 'exp' میانگین mu می‌خواهد: "
                    "kstest(x, 'CDF', 'exp', mu)")
            mu = params[0]
            if mu <= 0:
                err("kstest: میانگین توزیع نمایی مثبت است")
            return lambda x: np.where(x < 0, 0.0,
                                      1 - np.exp(-x / mu))
        if spec == "unif":
            if len(params) != 2:
                err("kstest: توزیع 'unif' کران a و b می‌خواهد")
            lo, hi = params
            if not hi > lo:
                err("kstest: در 'unif' باید b > a باشد")
            return lambda x: np.clip((x - lo) / (hi - lo), 0, 1)
        if spec == "lognorm":
            if len(params) != 2:
                err("kstest: توزیع 'lognorm' پارامتر mu و sigma "
                    "می‌خواهد")
            mu, sigma = params
            if sigma <= 0:
                err("kstest: sigma مثبت است")
            return lambda x: np.where(
                x <= 0, 0.0,
                special.ndtr((np.log(np.maximum(x, 1e-300)) - mu)
                             / sigma))
        if spec == "weibull":
            if len(params) != 2:
                err("kstest: توزیع 'weibull' مقیاس a و شکل b "
                    "می‌خواهد")
            a_scale, b_shape = params
            if a_scale <= 0 or b_shape <= 0:
                err("kstest: پارامترهای 'weibull' مثبت‌اند")
            return lambda x: np.where(
                x < 0, 0.0,
                1 - np.exp(-(x / a_scale) ** b_shape))
        err("kstest: توزیع شناخته نیست؛ یکی از 'norm' و 'exp' و "
            "'unif' و 'lognorm' و 'weibull' یا ماتریس [x F(x)] بده")

    def kstest(it, a):
        if not a:
            err("kstest یک ورودی می‌خواهد: [h, p, ksstat, cv] = "
                "kstest(x) یا kstest(x, 'CDF', 'norm', mu, sigma)")
        x = sample("kstest", a[0])
        n = len(x)
        rest = list(a[1:])
        # Split positional CDF specification from name-value pairs.
        cdf_spec = None
        cdf_params = []
        if rest and text_of(rest[0]) is not None and \
                text_of(rest[0]).strip().lower() == "cdf":
            rest.pop(0)
            if not rest:
                err("kstest: پس از 'CDF' نام توزیع یا ماتریس "
                    "[x F(x)] می‌آید")
            cdf_spec = rest.pop(0)
            while rest and text_of(rest[0]) is None:
                try:
                    cdf_params.append(float(scalar(rest.pop(0))))
                except EvalError:
                    err("kstest: پارامترهای توزیع اسکالرند")
        opts = name_value("kstest", rest, ["Alpha", "Tail"])
        alpha = alpha_of("kstest", opts)
        if "Tail" in opts:
            t = text_of(opts["Tail"])
            if t is None or t.strip().lower() != "unequal":
                err("kstest: فقط Tail برابر 'unequal' (دوطرفه) "
                    "پشتیبانی می‌شود")
        if cdf_spec is None:
            F = cdf_function("kstest", "norm", [])
        elif text_of(cdf_spec) is not None:
            F = cdf_function("kstest",
                             text_of(cdf_spec).strip().lower(),
                             cdf_params)
        else:
            table = as_array(cdf_spec)
            if not isinstance(table, np.ndarray) \
                    or table.ndim != 2 or table.shape[1] != 2 \
                    or table.shape[0] < 1:
                err("kstest: ماتریس CDF دو ستون [x F(x)] دارد")
            table = np.asarray(table, dtype=float)
            if cdf_params:
                err("kstest: با ماتریس CDF پارامتر جدا داده "
                    "نمی‌شود")
            xs, fs = table[:, 0], table[:, 1]
            if np.any(np.diff(xs) < 0):
                err("kstest: ستون x ماتریس CDF صعودی است")
            if np.any((fs < 0) | (fs > 1)) \
                    or np.any(np.diff(fs) < 0):
                err("kstest: ستون F(x) نامنزولی و در [0, 1] است")
            F = lambda v: np.interp(v, xs, fs, left=0.0, right=1.0)
        cdf_vals = np.clip(np.asarray(F(x), dtype=float), 0, 1)
        ecdf_after = np.arange(1, n + 1) / n
        ecdf_before = np.arange(0, n) / n
        d = float(max(np.max(ecdf_after - cdf_vals),
                      np.max(cdf_vals - ecdf_before)))
        p = min(max(ks_pvalue(d, n), 0.0), 1.0)
        cv = ks_critical(alpha, n)
        h = p <= alpha
        return multi_out(it, [logical_scalar(h),
                              np.array([[p]]), np.array([[d]]),
                              np.array([[cv]])])

    def kstest2(it, a):
        if len(a) < 2:
            err("kstest2 دو ورودی می‌خواهد: [h, p, ksstat] = "
                "kstest2(x, y)")
        x = sample("kstest2", a[0], "نمونهٔ نخست")
        y = sample("kstest2", a[1], "نمونهٔ دوم")
        opts = name_value("kstest2", list(a[2:]), ["Alpha", "Tail"])
        alpha = alpha_of("kstest2", opts)
        tail = "unequal"
        if "Tail" in opts:
            t = text_of(opts["Tail"])
            if t is None or t.strip().lower() not in (
                    "unequal", "larger", "smaller"):
                err("kstest2: Tail یکی از 'unequal' و 'larger' و "
                    "'smaller' است")
            tail = t.strip().lower()
        # Pooled ECDF difference at every distinct sample point.
        pooled = np.sort(np.concatenate([x, y]))
        cdf_x = np.searchsorted(x, pooled, side="right") / len(x)
        cdf_y = np.searchsorted(y, pooled, side="right") / len(y)
        diff = cdf_x - cdf_y
        d_plus = float(np.max(diff))
        d_minus = float(np.max(-diff))
        from scipy.stats import ks_2samp
        if tail == "unequal":
            d = max(d_plus, d_minus)
            p = float(ks_2samp(x, y, alternative="two-sided",
                               method="auto").pvalue)
        elif tail == "larger":
            # CDF of x larger than CDF of y (x stochastically smaller)
            d = d_plus
            p = float(ks_2samp(x, y, alternative="greater",
                               method="auto").pvalue)
        else:
            d = d_minus
            p = float(ks_2samp(x, y, alternative="less",
                               method="auto").pvalue)
        p = min(max(p, 0.0), 1.0)
        return multi_out(it, [logical_scalar(p <= alpha),
                              np.array([[p]]), np.array([[d]])])

    cat = "آمار و احتمال"
    return {
        "kstest": (kstest,
                   "[h, p, ksstat, cv] = kstest(x)  یا  kstest(x, "
                   "'CDF', 'norm', mu, sigma)\n"
                   "آزمون کولموگوروف-اسمیرنوف یک‌نمونه‌ای: ksstat "
                   "بیشترین فاصلهٔ تابع توزیع تجربی x از CDF فرضی، "
                   "p مقدار احتمال دقیق (توزیع kstwo) و cv مقدار "
                   "بحرانی در سطح Alpha (پیش‌فرض 0.05) است؛ h=1 "
                   "یعنی فرض صفر رد می‌شود. بی CDF نرمال استاندارد "
                   "آزموده می‌شود؛ توزیع‌ها: 'norm' با mu و sigma، "
                   "'exp' با میانگین، 'unif' با a و b، 'lognorm' با "
                   "mu و sigma و 'weibull' با مقیاس و شکل؛ یا "
                   "ماتریس [x F(x)] به جای نام توزیع.\n"
                   "مثال: [h, p, ksstat, cv] = kstest("
                   "[-0.5; 0.1; 0.3; 1.2])",
                   (-1, 4), cat),
        "kstest2": (kstest2,
                    "[h, p, ksstat] = kstest2(x, y)\n"
                    "آزمون کولموگوروف-اسمیرنوف دونمونه‌ای برابری "
                    "توزیع x و y: ksstat بیشترین فاصلهٔ دو تابع "
                    "توزیع تجربی و p مقدار احتمال (دقیق برای نمونهٔ "
                    "کوچک) است. گزینه‌ها: 'Alpha' (پیش‌فرض 0.05) و "
                    "'Tail' با 'unequal' (پیش‌فرض) و 'larger' "
                    "(CDF ایکس بزرگ‌تر) و 'smaller'.\n"
                    "مثال: [h, p, ksstat] = kstest2([1; 2; 3], "
                    "[4; 5; 6])",
                    (-1, 3), cat),
    }
