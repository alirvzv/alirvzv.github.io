"""Phase 415: postpred - posterior predictive checks.

Given observed data y and replicated datasets yRep (one row per
posterior draw, same length as y), computes Bayesian p-values
Pr(T(yRep) >= T(y)) for a battery of discrepancy statistics -
mean, sd, min, max, range, skewness, lag-1 autocorrelation and
the fraction above the observed median - plus a mid-p correction.
A p-value near 0 or 1 flags a feature of the data the model
cannot reproduce.  Optionally a custom discrepancy handle
T(y) -> scalar is checked as well.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = as_array(v)
        except EvalError:
            raise EvalError(f"postpred: {what} ماتریس عددی است") \
                from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"postpred: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"postpred: {what} باید متناهی باشد")
        return a

    def postpred(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "postpred دو یا سه ورودی می‌خواهد: [pvals, info] = "
                "postpred(y, yRep [, discrepancyFun])")
        yv = mat(a[0], "y")
        if min(yv.shape) != 1:
            raise EvalError("postpred: y بردار دادهٔ مشاهده‌شده است")
        y = yv.ravel()
        n = len(y)
        if n < 3:
            raise EvalError("postpred: دست‌کم سه مشاهده لازم است")
        y_rep = mat(a[1], "yRep")
        if y_rep.shape[1] != n:
            raise EvalError(
                "postpred: هر سطر yRep یک دادهٔ تکراری به طول y "
                "است")
        n_rep = y_rep.shape[0]
        if n_rep < 10:
            raise EvalError(
                "postpred: دست‌کم 10 دادهٔ تکراری لازم است تا "
                "p-value معنا داشته باشد")
        custom = None
        if len(a) == 3:
            custom = a[2]
            if not (isinstance(custom, str)
                    or type(custom).__name__ == "FunctionHandle"):
                raise EvalError(
                    "postpred: discrepancyFun دستگیرهٔ تابع "
                    "آمارهٔ اختلاف است")

        med_obs = float(np.median(y))

        def stats(M):
            """Discrepancy statistics for each row of M."""
            mean = M.mean(axis=1)
            cen = M - mean[:, None]
            sd = M.std(axis=1, ddof=1)
            m3 = np.mean(cen ** 3, axis=1)
            m2 = np.mean(cen ** 2, axis=1)
            skew = np.where(m2 > 0, m3 / np.maximum(m2, 1e-300) ** 1.5,
                            0.0)
            # Lag-1 autocorrelation per row.
            num_ac = np.sum(cen[:, :-1] * cen[:, 1:], axis=1)
            den_ac = np.sum(cen ** 2, axis=1)
            ac1 = np.where(den_ac > 0,
                           num_ac / np.maximum(den_ac, 1e-300), 0.0)
            return {
                "mean": mean,
                "sd": sd,
                "min": M.min(axis=1),
                "max": M.max(axis=1),
                "range": M.max(axis=1) - M.min(axis=1),
                "skewness": skew,
                "autocorr1": ac1,
                "fracAboveMedian": np.mean(M > med_obs, axis=1),
            }

        obs_stats = stats(y.reshape(1, -1))
        rep_stats = stats(y_rep)
        names = list(obs_stats)
        pvals = {}
        mid_p = {}
        for name in names:
            t_obs = float(obs_stats[name][0])
            t_rep = rep_stats[name]
            pvals[name] = float(np.mean(t_rep >= t_obs))
            mid_p[name] = float(np.mean(t_rep > t_obs)
                                + 0.5 * np.mean(t_rep == t_obs))
        if custom is not None:
            def call_custom(vec):
                if isinstance(custom, str):
                    out = it.call_named(
                        custom, [vec.reshape(-1, 1).copy()], 1)
                else:
                    out = it.call_handle(
                        custom, [vec.reshape(-1, 1).copy()], 1)
                arr = mat(out, "خروجی discrepancyFun")
                if arr.size != 1:
                    raise EvalError(
                        "postpred: discrepancyFun اسکالر برمی‌گرداند")
                return float(arr.ravel()[0])

            t_obs_c = call_custom(y)
            t_rep_c = np.array([call_custom(y_rep[i])
                                for i in range(n_rep)])
            names.append("custom")
            obs_stats["custom"] = np.array([t_obs_c])
            rep_stats["custom"] = t_rep_c
            pvals["custom"] = float(np.mean(t_rep_c >= t_obs_c))
            mid_p["custom"] = float(
                np.mean(t_rep_c > t_obs_c)
                + 0.5 * np.mean(t_rep_c == t_obs_c))

        # Flag statistics whose p-value is extreme (<0.05 or >0.95).
        flagged = [name for name in names
                   if pvals[name] < 0.05 or pvals[name] > 0.95]
        row = {
            "statNames": ", ".join(names),
            "pValues": np.array([pvals[nm] for nm in names])
            .reshape(1, -1),
            "midPValues": np.array([mid_p[nm] for nm in names])
            .reshape(1, -1),
            "observed": np.array([float(obs_stats[nm][0])
                                  for nm in names]).reshape(1, -1),
            "repMean": np.array([float(rep_stats[nm].mean())
                                 for nm in names]).reshape(1, -1),
            "repSd": np.array([float(rep_stats[nm].std(ddof=1))
                               for nm in names]).reshape(1, -1),
            "flagged": ", ".join(flagged) if flagged else "",
            "nRep": num(n_rep),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [row["pValues"], info])

    help_text = (
        "[pvals, info] = postpred(y, yRep [, discrepancyFun])\n"
        "بررسی پیش‌بینی پسین: برای دادهٔ مشاهده‌شده y و داده‌های "
        "تکراری yRep (هر سطر یک کشش پسین، هم‌طول y) مقدار "
        "p بیزی Pr(T(yRep) >= T(y)) برای آماره‌های اختلاف میانگین، "
        "انحراف، کمینه، بیشینه، دامنه، چولگی، خودهمبستگی وقفهٔ یک "
        "و سهم بالای میانه حساب می‌شود؛ p نزدیک صفر یا یک ویژگی‌ای "
        "را نشان می‌دهد که مدل بازتولیدش نمی‌کند و در info.flagged "
        "می‌آید. discrepancyFun آمارهٔ دلخواه شما را هم می‌سنجد.\n"
        "مثال: rng(5); y = randn(20, 1); yRep = randn(500, 20); "
        "[p, info] = postpred(y, yRep)")
    return {"postpred": (postpred, help_text, (-1, 2),
                         "آمار و احتمال")}
