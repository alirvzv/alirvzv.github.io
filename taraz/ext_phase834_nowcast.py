"""Phase 834: nowcast -- reporting-delay truncation correction.

Observed counts by event day are right-truncated: a case from
day t is only seen if its reporting delay is at most T-t.  With
delay pmf d (d[0] = same day), completeness F(T-t) is the delay
CDF and the corrected count is observed / F, with binomial
standard error sqrt(obs*(1-F))/F.
"""
import math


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
            raise EvalError(f"nowcast: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"nowcast: {name} بردار ناتهی متناهی "
                            "است")
        return arr.ravel()

    def nowcast(it, a):
        if len(a) != 2:
            raise EvalError("nowcast دو ورودی می‌خواهد: "
                            "[corrected, info] = nowcast(observed, "
                            "delayPmf)")
        obs = vec(a[0], "observed")
        delay = vec(a[1], "delayPmf")
        if np.any(obs < 0):
            raise EvalError("nowcast: observed شمار موارد نامنفی "
                            "است (از کهنه‌ترین روز تا امروز)")
        if np.any(delay < 0) or delay.sum() <= 0:
            raise EvalError("nowcast: delayPmf توزیع تأخیر گزارش "
                            "نامنفی است؛ عضو k احتمال گزارش با "
                            "k روز تأخیر")
        delay = delay / delay.sum()
        cdf = np.cumsum(delay)
        n = len(obs)
        completeness = np.array(
            [cdf[min(n - 1 - t, len(cdf) - 1)] for t in range(n)])
        if np.any(completeness <= 0):
            raise EvalError("nowcast: کامل‌بودن یک روز صفر است "
                            "(تأخیر صفر ناممکن) و تصحیح آن روز "
                            "تعریف نمی‌شود")
        corrected = obs / completeness
        se = np.sqrt(obs * (1 - completeness)) / completeness
        fields = ["completeness", "standardError",
                  "totalObserved", "totalCorrected",
                  "lastCompleteness", "meanDelay"]
        row = {
            "completeness": np.array([completeness]),
            "standardError": np.array([se]),
            "totalObserved": num(obs.sum()),
            "totalCorrected": num(corrected.sum()),
            "lastCompleteness": num(completeness[-1]),
            "meanDelay": num(float(np.sum(
                delay * np.arange(len(delay), dtype=float)))),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([corrected]), info])

    return {
        "nowcast": (
            nowcast,
            "[corrected, info] = nowcast(observed, delayPmf)\n"
            "اکنون‌بینی همه‌گیری: شمار مشاهده‌شده برحسب روز رخداد "
            "(از کهنه‌ترین تا امروز) به‌سبب تأخیر گزارش راست‌بریده "
            "است؛ با توزیع تأخیر delayPmf که عضو k آن احتمال "
            "گزارش با k روز تأخیر است، کامل‌بودن هر روز CDF تأخیر "
            "تا امروز است و شمار تصحیح‌شده observed/completeness. "
            "info کامل‌بودن و خطای معیار دوجمله‌ای هر روز، مجموع‌ها "
            "و میانگین تأخیر را می‌دهد. روزهای کهنه‌تر از پشتیبانی "
            "تأخیر دست‌نخورده می‌مانند.\n"
            "مثال: [corrected, info] = nowcast([80 95 110 90 60 "
            "35], [0.2 0.4 0.25 0.15])",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
