"""Phase 291: adtest and jbtest - normality tests.

Replacement topic: the requested names 'kstest'/'kstest2' already
exist in mr.BUILTINS (phase 217).  Anderson-Darling (estimated mean
and variance, Stephens adjustment, Marsaglia-Marsaglia p-value) is
more powerful in the tails than KS; Jarque-Bera uses skewness and
kurtosis with an exact chi-square(2) p-value exp(-JB/2).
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

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def sample(name, v):
        if text_of(v) is not None:
            err(f"{name}: x بردار عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0 or min(a.shape) != 1:
            err(f"{name}: x بردار ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: x باید حقیقی باشد")
            a = a.real
        a = a.ravel().astype(float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: x باید متناهی باشد (NaN و Inf نه)")
        if len(a) < 8:
            err(f"{name}: دست‌کم 8 مشاهده لازم است")
        if a.std(ddof=1) == 0:
            err(f"{name}: نمونه ثابت است؛ آزمون معنا ندارد")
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

    def ad_pvalue(a2star):
        # Marsaglia & Marsaglia (2004) piecewise approximation for
        # the adjusted statistic with estimated parameters.
        a = a2star
        if a < 0.2:
            return 1.0 - math.exp(-13.436 + 101.14 * a
                                  - 223.73 * a * a)
        if a < 0.34:
            return 1.0 - math.exp(-8.318 + 42.796 * a
                                  - 59.938 * a * a)
        if a < 0.6:
            return math.exp(0.9177 - 4.279 * a - 1.38 * a * a)
        return math.exp(1.2937 - 5.709 * a + 0.0186 * a * a)

    # Stephens critical values for A2* (estimated mu, sigma).
    AD_CV = [(0.10, 0.631), (0.05, 0.752), (0.025, 0.873),
             (0.01, 1.035)]

    def adtest(it, a):
        if not a:
            err("adtest یک ورودی می‌خواهد: [h, p, stat, cv] = "
                "adtest(x)")
        x = sample("adtest", a[0])
        opts = name_value("adtest", list(a[1:]), ["Alpha"])
        alpha = alpha_of("adtest", opts)
        n = len(x)
        xs = np.sort(x)
        mu, sd = x.mean(), x.std(ddof=1)
        from scipy.special import ndtr
        cdf = np.clip(ndtr((xs - mu) / sd), 1e-15, 1 - 1e-15)
        i = np.arange(1, n + 1)
        a2 = -n - np.sum((2 * i - 1)
                         * (np.log(cdf)
                            + np.log(1 - cdf[::-1]))) / n
        a2star = a2 * (1 + 0.75 / n + 2.25 / n ** 2)
        p = min(max(ad_pvalue(a2star), 0.0), 1.0)
        # Critical value at alpha by interpolation on log(alpha).
        alphas = np.array([c[0] for c in AD_CV])
        cvs = np.array([c[1] for c in AD_CV])
        if alpha >= alphas[0]:
            cv = float(cvs[0])
        elif alpha <= alphas[-1]:
            cv = float(cvs[-1])
        else:
            cv = float(np.interp(math.log(alpha),
                                 np.log(alphas[::-1]), cvs[::-1]))
        h = 1.0 if p < alpha else 0.0
        stats = StructArray(
            ["statistic", "adjusted", "mean", "std", "n", "alpha"],
            [[{"statistic": num(a2), "adjusted": num(a2star),
               "mean": num(mu), "std": num(sd), "n": num(n),
               "alpha": num(alpha)}]])
        return multi_out(it, [num(h), num(p), stats, num(cv)])

    def jbtest(it, a):
        if not a:
            err("jbtest یک ورودی می‌خواهد: [h, p, stat, cv] = "
                "jbtest(x)")
        x = sample("jbtest", a[0])
        opts = name_value("jbtest", list(a[1:]), ["Alpha"])
        alpha = alpha_of("jbtest", opts)
        n = len(x)
        xc = x - x.mean()
        m2 = np.mean(xc ** 2)
        skew = np.mean(xc ** 3) / m2 ** 1.5
        kurt = np.mean(xc ** 4) / m2 ** 2  # raw kurtosis, normal = 3
        jb = n / 6.0 * (skew ** 2 + (kurt - 3.0) ** 2 / 4.0)
        p = math.exp(-jb / 2.0)  # chi-square with 2 dof, exact
        cv = -2.0 * math.log(alpha)
        h = 1.0 if p < alpha else 0.0
        stats = StructArray(
            ["statistic", "skewness", "kurtosis", "n", "alpha"],
            [[{"statistic": num(jb), "skewness": num(skew),
               "kurtosis": num(kurt), "n": num(n),
               "alpha": num(alpha)}]])
        return multi_out(it, [num(h), num(p), stats, num(cv)])

    cat = "آمار و احتمال"
    return {
        "adtest": (adtest,
                   "[h, p, stat, cv] = adtest(x, 'Alpha', 0.05)\n"
                   "آزمون اندرسون-دارلینگ نرمال‌بودن با میانگین و "
                   "واریانس برآوردی از خود نمونه: h یک است اگر فرض "
                   "نرمال در سطح Alpha رد شود، p مقدار احتمال، "
                   "stat ساختاری با statistic و adjusted (آمارهٔ "
                   "تعدیل‌شدهٔ استفنز) و cv مقدار بحرانی است. به "
                   "دم‌های توزیع حساس‌تر از کولموگوروف-اسمیرنوف "
                   "است.\n"
                   "مثال: [h, p, stat, cv] = adtest([0.1; -0.5; "
                   "1.2; 0.3; -1.1; 0.8; -0.2; 0.4; 1.5; -0.7])",
                   (-1, 4), cat),
        "jbtest": (jbtest,
                   "[h, p, stat, cv] = jbtest(x, 'Alpha', 0.05)\n"
                   "آزمون جارک-برا نرمال‌بودن بر پایهٔ چولگی و "
                   "کشیدگی: آماره n/6*(S^2+(K-3)^2/4) و p دقیق از "
                   "کای‌دو با دو درجهٔ آزادی است. stat دارای "
                   "statistic و skewness و kurtosis (کشیدگی خام، "
                   "نرمال برابر 3) است.\n"
                   "مثال: [h, p, stat, cv] = jbtest([0.1; -0.5; "
                   "1.2; 0.3; -1.1; 0.8; -0.2; 0.4; 1.5; -0.7])",
                   (-1, 4), cat),
    }
