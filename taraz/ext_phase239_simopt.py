"""Phase 239: simulation optimisation - ranking and selection."""

import math
from statistics import NormalDist

_NORM = NormalDist()


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"simopt: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"simopt: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"simopt: {what} باید ماتریس ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"simopt: {what} نباید NaN یا Inf داشته باشد")
        return a

    def simopt(it, a):
        if not 1 <= len(a) <= 4:
            raise EvalError(
                "simopt از یک تا چهار ورودی می‌خواهد: simopt(X) یا "
                "simopt(X, 'min') یا simopt(X, sense, delta, alpha)")
        X = _mat(a[0], "X (سطر هر گزینه، ستون هر تکرار شبیه‌سازی)")
        k, reps = X.shape
        if k < 2:
            raise EvalError(
                "simopt: دست‌کم دو گزینه (دو سطر) برای رتبه‌بندی لازم است")
        if reps < 2:
            raise EvalError(
                "simopt: هر گزینه دست‌کم دو تکرار می‌خواهد تا پراکندگی "
                "برآورد شود")
        sense = "max"
        if len(a) >= 2:
            text = H["text_of"](a[1])
            if text is None or text.strip().lower() not in ("max", "min"):
                raise EvalError(
                    "simopt: sense یکی از 'max' و 'min' است")
            sense = text.strip().lower()
        delta = None
        if len(a) >= 3:
            d = _mat(a[2], "delta (ناحیهٔ بی‌تفاوتی)")
            if d.size != 1 or d.ravel()[0] <= 0:
                raise EvalError("simopt: delta باید اسکالر مثبت باشد")
            delta = float(d.ravel()[0])
        alpha = 0.05
        if len(a) >= 4:
            al = _mat(a[3], "alpha")
            if al.size != 1 or not 0 < al.ravel()[0] < 0.5:
                raise EvalError(
                    "simopt: alpha میان 0 و 0.5 است (پیش‌فرض 0.05)")
            alpha = float(al.ravel()[0])
        means = X.mean(axis=1)
        sds = X.std(axis=1, ddof=1)
        ses = sds / np.sqrt(reps)
        # t critical value for the mean CIs (scipy when available).
        try:
            from scipy import stats as _stats
            t_crit = float(_stats.t.ppf(1 - alpha / 2, reps - 1))
        except Exception:
            t_crit = _NORM.inv_cdf(1 - alpha / 2)
        sign = 1.0 if sense == "max" else -1.0
        best = int(np.argmax(sign * means))
        if delta is None:
            gaps = np.abs(means - means[best])
            gaps = gaps[gaps > 0]
            delta = float(gaps.min()) if gaps.size else float(
                max(sds.max(), 1e-12))
        # Pairwise normal approximation of P(correct selection):
        # product over rivals of Phi(gap / SE of the difference),
        # treating the comparisons as independent.
        pcs = 1.0
        prob_beat_best = np.full(k, 0.5)
        diff_vs_best = sign * (means[best] - means)
        separated = True
        z_bonf = _NORM.inv_cdf(1 - alpha / max(k - 1, 1))
        for i in range(k):
            if i == best:
                continue
            se_diff = math.sqrt(ses[best] ** 2 + ses[i] ** 2)
            gap = diff_vs_best[i]
            if se_diff == 0:
                p_win = 1.0 if gap > 0 else 0.5 if gap == 0 else 0.0
            else:
                p_win = _NORM.cdf(gap / se_diff)
            pcs *= p_win
            prob_beat_best[i] = 1.0 - p_win
            if gap - z_bonf * se_diff <= 0:
                separated = False
        # Rinott-style normal approximation of the replications needed
        # for an indifference-zone guarantee at level 1-alpha.
        h_const = z_bonf
        required = np.maximum(
            reps, np.ceil((h_const * sds / delta) ** 2)).astype(float)
        table = np.column_stack([
            means, sds, ses, means - t_crit * ses,
            means + t_crit * ses, diff_vs_best, prob_beat_best,
            required])
        fields = ["best", "approxPCS", "separated", "delta", "alpha",
                  "sense", "numAlternatives", "replications"]
        summary = H["StructArray"](fields, [[{
            "best": np.array([[float(best + 1)]]),
            "approxPCS": np.array([[float(pcs)]]),
            "separated": np.array([[1.0 if separated else 0.0]]),
            "delta": np.array([[delta]]),
            "alpha": np.array([[alpha]]),
            "sense": sense,
            "numAlternatives": np.array([[float(k)]]),
            "replications": np.array([[float(reps)]]),
        }]])
        return H["multi_out"](it, [
            np.array([[float(best + 1)]]), table, summary])

    help_text = (
        "[best, table, summary] = simopt(X)  یا  simopt(X, 'min')  یا  "
        "simopt(X, sense, delta, alpha)\n"
        "رتبه‌بندی و انتخاب در بهینه‌سازی شبیه‌سازی: هر سطر X تکرارهای "
        "یک گزینه است و sense جهت بهینه‌سازی ('max' پیش‌فرض یا 'min'). "
        "best گزینهٔ برگزیده از روی میانگین نمونه است؛ table ستون‌های "
        "[میانگین، انحراف معیار، خطای معیار، کران پایین و بالای فاصلهٔ "
        "اطمینان میانگین، فاصله از بهترین در جهت مطلوب، احتمال تقریبی "
        "شکست‌دادن بهترین، تکرار لازم تقریبی برای تضمین ناحیهٔ بی‌تفاوتی "
        "delta در سطح 1-alpha] را دارد و summary احتمال تقریبی انتخاب "
        "درست (حاصل‌ضرب نرمال مقایسه‌های دوبه‌دو) و جداافتادگی آماری "
        "بهترین از همهٔ رقیب‌ها با تصحیح بونفرونی را گزارش می‌کند.\n"
        "مثال: [b, t, s] = simopt([10 11 9 10; 7 8 6 7])")
    return {"simopt": (simopt, help_text, (-1, 3),
                       "جعبه‌ابزار مهندسی صنایع")}
