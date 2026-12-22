"""Phase 551: work_sampling -- proportions, confidence intervals.

Counts per activity category from random instantaneous observations.
Proportion p = count / N with a normal-approximation interval
p +- z * sqrt(p(1-p)/N), clipped to [0, 1]; required observations
for absolute precision e: ceil(z^2 p(1-p) / e^2) per category.
z comes from Acklam's inverse-normal approximation.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) \
                or np.iscomplexobj(a) or a.size == 0 \
                or min(a.shape) != 1:
            raise EvalError(
                f"work_sampling: {what} باید بردار حقیقی باشد")
        x = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError(f"work_sampling: {what} باید متناهی باشد")
        return x

    def scalar(v, what):
        x = vec(v, what)
        if x.size != 1:
            raise EvalError(f"work_sampling: {what} اسکالر است")
        return float(x[0])

    def z_of(conf):
        # Acklam's rational approximation to the inverse normal CDF.
        p = 0.5 + conf / 2.0
        a = [-3.969683028665376e+01, 2.209460984245205e+02,
             -2.759285104469687e+02, 1.383577518672690e+02,
             -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02,
             -1.556989798598866e+02, 6.680131188771972e+01,
             -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01,
             -2.400758277161838e+00, -2.549732539343734e+00,
             4.374664141464968e+00, 2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01,
             2.445134137142996e+00, 3.754408661907416e+00]
        plow, phigh = 0.02425, 1 - 0.02425
        if p < plow:
            q = math.sqrt(-2 * math.log(p))
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q
                     + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q
                                              + d[2]) * q + d[3]) * q
                                             + 1)
        if p > phigh:
            q = math.sqrt(-2 * math.log(1 - p))
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q
                      + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q
                                               + d[2]) * q + d[3]) * q
                                              + 1)
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r
                 + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r
                                               + b[2]) * r + b[3]) * r
                                              + b[4]) * r + 1)

    def work_sampling(it, a):
        if len(a) not in (1, 2, 3):
            raise EvalError(
                "work_sampling یک تا سه ورودی می‌خواهد: "
                "[props, info] = work_sampling(counts, confidence, "
                "precision)")
        counts = vec(a[0], "شمارش هر دسته")
        conf = scalar(a[1], "سطح اطمینان") if len(a) >= 2 else 0.95
        precision = scalar(a[2], "دقت مطلق") if len(a) == 3 else 0.05
        if np.any(counts < 0) or np.sum(counts) <= 0:
            raise EvalError(
                "work_sampling: شمارش‌ها نامنفی و مجموعشان مثبت است")
        if not 0 < conf < 1:
            raise EvalError(
                "work_sampling: سطح اطمینان میان صفر و یک است")
        if not 0 < precision < 1:
            raise EvalError(
                "work_sampling: دقت مطلق میان صفر و یک است")

        total = float(np.sum(counts))
        props = counts / total
        z = z_of(conf)
        margin = z * np.sqrt(props * (1 - props) / total)
        required = np.ceil(z ** 2 * props * (1 - props)
                           / precision ** 2)
        fields = ["proportions", "lower", "upper", "margin",
                  "totalObs", "zValue", "requiredObs",
                  "requiredObsMax", "adequate"]
        row = {
            "proportions": props.reshape(1, -1),
            "lower": np.clip(props - margin, 0, 1).reshape(1, -1),
            "upper": np.clip(props + margin, 0, 1).reshape(1, -1),
            "margin": margin.reshape(1, -1),
            "totalObs": num(total),
            "zValue": num(z),
            "requiredObs": required.reshape(1, -1),
            "requiredObsMax": num(np.max(required)),
            "adequate": H["logical_scalar"](
                bool(total >= np.max(required))),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [props.reshape(1, -1), info])

    return {"work_sampling": (
        work_sampling,
        "[props, info] = work_sampling(counts, confidence, precision)\n"
        "نمونه‌برداری کار: counts شمار مشاهدهٔ لحظه‌ای هر دستهٔ "
        "فعالیت است؛ props سهم هر دسته و info بازهٔ اطمینان نرمال "
        "p +- z*sqrt(p(1-p)/N) و شمار مشاهدهٔ لازم برای دقت مطلق "
        "precision را می‌دهد. پیش‌فرض اطمینان 0.95 و دقت 0.05 است.\n"
        "مثال: [props, info] = work_sampling([80 20], 0.95, 0.05)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
