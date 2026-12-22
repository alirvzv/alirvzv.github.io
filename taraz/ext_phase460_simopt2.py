"""Phase 460: simulation optimisation - Rinott sizing plus OCBA.

Stronger companion to simopt (phase 239): from pilot replications it
sizes the second stage with a Bonferroni-t Rinott-style rule for an
indifference zone delta at level 1-alpha, and allocates any extra
replication budget by OCBA (optimal computing budget allocation),
which spends replications where the selection is actually in doubt.
The approximate probability of correct selection is the pairwise
normal product.
"""
import math

from scipy import stats


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"simopt2: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"simopt2: {what} ماتریس عددی ناتهی و "
                            "متناهی است")
        return a

    def sc(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"simopt2: {what} اسکالر است")
        return float(a.ravel()[0])

    def simopt2(it, a):
        if not 1 <= len(a) <= 5:
            raise EvalError("simopt2 یک تا پنج ورودی می‌خواهد: "
                            "[best, table, info] = simopt2(X, sense, "
                            "delta, alpha, budget)")
        X = mat(a[0], "X")
        k, n0 = X.shape
        if k < 2:
            raise EvalError("simopt2: دست‌کم دو گزینه (دو سطر X) لازم "
                            "است")
        if n0 < 2:
            raise EvalError("simopt2: هر گزینه دست‌کم دو تکرار "
                            "آزمایشی می‌خواهد")
        sense = "max"
        if len(a) >= 2:
            text = H["text_of"](a[1])
            if text is None or text.strip().lower() not in ("max",
                                                            "min"):
                raise EvalError("simopt2: sense یکی از 'max' و 'min' "
                                "است")
            sense = text.strip().lower()
        means = np.mean(X, axis=1)
        sds = np.std(X, axis=1, ddof=1)
        if len(a) >= 3:
            delta = sc(a[2], "delta")
        else:
            spread = float(np.max(means) - np.min(means))
            delta = spread / 10 if spread > 0 else \
                max(float(np.mean(sds)) / 2, 1e-12)
        alpha = sc(a[3], "alpha") if len(a) >= 4 else 0.05
        budget = sc(a[4], "budget") if len(a) >= 5 else 0.0
        if delta <= 0:
            raise EvalError("simopt2: delta (ناحیهٔ بی‌تفاوتی) مثبت "
                            "است")
        if not 0 < alpha < 0.5:
            raise EvalError("simopt2: alpha میان 0 و 0.5 است")
        if budget < 0 or budget != int(budget):
            raise EvalError("simopt2: budget (تکرار افزوده برای "
                            "تخصیص OCBA) عدد صحیح نامنفی است")
        budget = int(budget)

        sign = 1.0 if sense == "max" else -1.0
        best = int(np.argmax(sign * means))
        # Bonferroni-t Rinott-style second-stage sizing.
        h = float(stats.t.ppf(1 - alpha / (k - 1), n0 - 1))
        required = np.maximum(
            n0, np.ceil((h * sds / delta) ** 2)).astype(int)
        additional = required - n0

        # OCBA allocation of the extra budget.
        alloc = np.zeros(k, dtype=int)
        if budget > 0:
            diff = np.maximum(np.abs(means - means[best]), delta)
            w = np.zeros(k)
            for i in range(k):
                if i != best:
                    w[i] = (sds[i] / diff[i]) ** 2
            w[best] = sds[best] * math.sqrt(
                float(np.sum((w / np.maximum(sds, 1e-300)) ** 2))
                - (w[best] / max(sds[best], 1e-300)) ** 2)
            if np.sum(w) <= 0:
                w = np.ones(k)
            raw = budget * w / np.sum(w)
            alloc = np.floor(raw).astype(int)
            leftover = budget - int(np.sum(alloc))
            order = np.argsort(-(raw - alloc))
            for i in order[:leftover]:
                alloc[i] += 1

        # Pairwise-normal probability each system beats all others.
        prob_best = np.ones(k)
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                se = math.sqrt(sds[i] ** 2 / n0 + sds[j] ** 2 / n0)
                gap = sign * (means[i] - means[j])
                prob_best[i] *= float(stats.norm.cdf(gap / se)) \
                    if se > 0 else (1.0 if gap > 0 else 0.5)
        table = np.column_stack([means, sds, required, additional,
                                 alloc, prob_best])
        fields = ["bestMean", "pcs", "bonferroniT", "delta", "alpha",
                  "totalAdditionalNeeded", "budget", "pilotReps"]
        row = {
            "bestMean": num(means[best]),
            "pcs": num(prob_best[best]),
            "bonferroniT": num(h),
            "delta": num(delta),
            "alpha": num(alpha),
            "totalAdditionalNeeded": num(np.sum(additional)),
            "budget": num(budget),
            "pilotReps": num(n0),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [num(best + 1), table, info])

    return {"simopt2": (
        simopt2,
        "[best, table, info] = simopt2(X, sense, delta, alpha, "
        "budget)\n"
        "بهینه‌سازی شبیه‌سازی با رتبه‌بندی و انتخاب پیشرفته: هر سطر X "
        "تکرارهای آزمایشی یک گزینه و sense جهت بهینه‌سازی است. مرحلهٔ "
        "دوم با قاعدهٔ رینات با t بونفرونی برای ناحیهٔ بی‌تفاوتی delta "
        "در سطح 1-alpha اندازه‌گذاری می‌شود و بودجهٔ تکرار افزودهٔ "
        "budget با تخصیص بهینهٔ OCBA میان گزینه‌ها پخش می‌شود تا "
        "تکرار آنجا خرج شود که انتخاب واقعاً مردد است. table ستون‌های "
        "[میانگین، انحراف معیار، تکرار کل لازم، تکرار افزودهٔ لازم، "
        "تخصیص OCBA، احتمال تقریبی بهترین‌بودن] و info احتمال تقریبی "
        "انتخاب درست و ثابت t را می‌دهد.\n"
        "مثال: [b, t, s] = simopt2([9 11; 6 8], 'max', 1, 0.05, 100)",
        (-1, 3), "جعبه‌ابزار مهندسی صنایع")}
