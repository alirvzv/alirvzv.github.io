"""Phase 420: archtest - Engle's ARCH Lagrange-multiplier test.

Regress squared (demeaned) returns on a constant and q of their
lags; LM = T_used * R^2 is chi-square(q) under the null of no
ARCH.  info also carries the Ljung-Box statistic on squared
returns at the same lag order, so the two diagnostics can be
read side by side before fitting a GARCH-family model.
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

    def archtest(it, a):
        if not a:
            err("archtest یک ورودی می‌خواهد: [h, p, stat, info] "
                "= archtest(r)")
        if text_of(a[0]) is not None:
            err("archtest: r بردار بازده عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err("archtest: r بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("archtest: r باید حقیقی باشد")
            arr = arr.real
        r = arr.ravel().astype(float)
        if not np.all(np.isfinite(r)):
            err("archtest: بازده‌ها باید متناهی باشند")
        n = len(r)
        if n < 30:
            err("archtest: دست‌کم 30 مشاهده لازم است")
        if r.std() == 0:
            err("archtest: سری ثابت است؛ اثر ARCH معنا ندارد")
        opts = name_value("archtest", list(a[1:]),
                          ["Lags", "Alpha", "Mean"])
        q = 5
        if "Lags" in opts:
            try:
                qf = float(scalar(opts["Lags"]))
            except EvalError:
                err("archtest: Lags عدد صحیح مثبت است")
            if qf != int(qf) or qf < 1 or qf > n // 4:
                err("archtest: Lags عدد صحیح مثبت و کوچک نسبت به "
                    "طول سری است")
            q = int(qf)
        alpha = 0.05
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err("archtest: Alpha عددی میان 0 و 1 است")
            if not 0 < alpha < 1:
                err("archtest: Alpha عددی میان 0 و 1 است")
        mean = float(r.mean())
        if "Mean" in opts:
            try:
                mean = float(scalar(opts["Mean"]))
            except EvalError:
                err("archtest: Mean عدد اسکالر است")
            if not np.isfinite(mean):
                err("archtest: Mean باید متناهی باشد")
        e2 = (r - mean) ** 2
        dep = e2[q:]
        X = np.column_stack([np.ones(n - q)] +
                            [e2[q - i:n - i] for i in range(1, q + 1)])
        beta, *_ = np.linalg.lstsq(X, dep, rcond=None)
        resid = dep - X @ beta
        tss = float(((dep - dep.mean()) ** 2).sum())
        r2 = 1.0 - float(resid @ resid) / tss if tss > 0 else 0.0
        r2 = max(r2, 0.0)
        stat = (n - q) * r2
        from scipy.stats import chi2
        p = float(chi2.sf(stat, q))
        h = 1.0 if p < alpha else 0.0
        # Ljung-Box on squared returns.
        d = e2 - e2.mean()
        denom = float(d @ d)
        lb = 0.0
        acf = np.empty(q)
        for j in range(1, q + 1):
            rho = float(d[j:] @ d[:-j]) / denom if denom > 0 else 0.0
            acf[j - 1] = rho
            lb += rho * rho / (n - j)
        lb *= n * (n + 2)
        info = StructArray(
            ["lags", "r2", "coef", "lbStat", "lbP", "acfSq",
             "nobs", "alpha", "mean"],
            [[{"lags": num(q), "r2": num(r2),
               "coef": beta.reshape(1, -1),
               "lbStat": num(lb), "lbP": num(float(chi2.sf(lb, q))),
               "acfSq": acf.reshape(-1, 1), "nobs": num(n - q),
               "alpha": num(alpha), "mean": num(mean)}]])
        return multi_out(it, [num(h), num(p), num(stat), info])

    return {"archtest": (
        archtest,
        "[h, p, stat, info] = archtest(r, 'Lags', 5)\n"
        "آزمون اثر ARCH انگل: رگرسیون مربع بازده‌های بی‌میانگین بر "
        "ثابت و Lags وقفهٔ خودشان؛ stat برابر T*R^2 و زیر فرض "
        "صفرِ نبود ARCH توزیع chi-square با Lags درجهٔ آزادی "
        "دارد و h=1 یعنی رد آن در سطح Alpha (پیش‌فرض 0.05). "
        "info آمارهٔ Ljung-Box روی مربع بازده‌ها و خودهمبستگی‌های "
        "آن را نیز می‌دهد تا پیش از برازش GARCH هر دو شاهد با هم "
        "خوانده شوند. میانگین نمونه کم می‌شود مگر 'Mean' داده شود.\n"
        "مثال: [h, p, stat] = archtest(0.01*sin((1:300)') .* "
        "(1 + 0.8*sin((1:300)'/25)))",
        (-1, 4), "مالی و اقتصادسنجی")}
