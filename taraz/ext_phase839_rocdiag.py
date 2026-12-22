"""Phase 839: rocdiag -- diagnostic ROC with DeLong interval.

AUC is the Mann-Whitney statistic (ties count one half); its
variance is DeLong's structural-components estimator.  The
operating point maximises Youden's J (ties broken by higher
specificity); PPV/NPV use a supplied prevalence or the sample
prevalence.  Distinct from perfcurve: this is the diagnostic
summary -- interval, threshold, predictive values -- in one call.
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

    def vec(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"rocdiag: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"rocdiag: {name} بردار ناتهی متناهی "
                            "است")
        return arr.ravel()

    def rocdiag(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError("rocdiag دو یا سه ورودی می‌خواهد: "
                            "[auc, info] = rocdiag(scores, labels, "
                            "prevalence)")
        scores = vec(a[0], "scores")
        labels = vec(a[1], "labels")
        if len(scores) != len(labels):
            raise EvalError("rocdiag: scores و labels هم‌طول‌اند")
        if len(scores) > 20000:
            raise EvalError("rocdiag: دست‌بالای 20000 نمونه "
                            "پذیرفته می‌شود")
        if not np.all(np.isin(labels, [0.0, 1.0])):
            raise EvalError("rocdiag: labels فقط 0 (سالم) و 1 "
                            "(بیمار) است")
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            raise EvalError("rocdiag: هر دو کلاس سالم و بیمار "
                            "باید نمونه داشته باشند")
        prevalence = float(len(pos) / len(scores))
        if len(a) == 3:
            try:
                prevalence = float(H["scalar"](a[2]))
            except Exception:
                raise EvalError("rocdiag: prevalence اسکالر است") \
                    from None
            if not 0 < prevalence < 1:
                raise EvalError("rocdiag: prevalence شیوع میان 0 "
                                "و 1 است")
        # psi matrix: 1 if pos > neg, 0.5 on ties.
        diff = pos[:, None] - neg[None, :]
        psi = (diff > 0).astype(float) + 0.5 * (diff == 0)
        auc = float(psi.mean())
        v10 = psi.mean(axis=1)
        v01 = psi.mean(axis=0)
        var = 0.0
        if len(pos) > 1:
            var += float(np.var(v10, ddof=1)) / len(pos)
        if len(neg) > 1:
            var += float(np.var(v01, ddof=1)) / len(neg)
        se = math.sqrt(var)
        z = norm.ppf(0.975)
        ci = [max(0.0, auc - z * se), min(1.0, auc + z * se)]
        thresholds = np.unique(scores)[::-1]
        best = None
        for thr in thresholds:
            sens = float(np.mean(pos >= thr))
            spec = float(np.mean(neg < thr))
            key = (sens + spec - 1, spec)
            if best is None or key > best[0]:
                best = (key, float(thr), sens, spec)
        _, thr, sens, spec = best
        ppv_denom = sens * prevalence \
            + (1 - spec) * (1 - prevalence)
        npv_denom = spec * (1 - prevalence) \
            + (1 - sens) * prevalence
        ppv = sens * prevalence / ppv_denom if ppv_denom else 0.0
        npv = spec * (1 - prevalence) / npv_denom \
            if npv_denom else 0.0
        fields = ["aucSE", "aucCI", "threshold", "sensitivity",
                  "specificity", "youdenJ", "ppv", "npv",
                  "prevalence", "nPos", "nNeg"]
        row = {
            "aucSE": num(se),
            "aucCI": np.array([ci]),
            "threshold": num(thr),
            "sensitivity": num(sens),
            "specificity": num(spec),
            "youdenJ": num(sens + spec - 1),
            "ppv": num(ppv),
            "npv": num(npv),
            "prevalence": num(prevalence),
            "nPos": num(len(pos)),
            "nNeg": num(len(neg)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(auc), info])

    return {
        "rocdiag": (
            rocdiag,
            "[auc, info] = rocdiag(scores, labels, prevalence)\n"
            "تحلیل ROC تشخیصی: نمرهٔ بالاتر یعنی بیمارتر و labels "
            "صفر سالم و یک بیمار است. AUC آمارهٔ من–ویتنی است "
            "(تساوی نیم) و بازهٔ اطمینانش با واریانس دلانگ. "
            "نقطهٔ کار آستانه‌ای است که شاخص یودن "
            "حساسیت+ویژگی-1 را بیشینه می‌کند و ارزش‌های اخباری "
            "مثبت و منفی با شیوع داده‌شده (پیش‌فرض شیوع نمونه) "
            "حساب می‌شوند. info خطای AUC، آستانه، حساسیت، ویژگی "
            "و ارزش‌های اخباری را می‌دهد.\n"
            "مثال: [auc, info] = rocdiag([0.9 0.8 0.4 0.7 0.3 "
            "0.2], [1 1 1 0 0 0], 0.1)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
