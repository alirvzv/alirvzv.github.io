"""Phase 550: timestudy -- stopwatch time study, standard time.

Observed times as a matrix (rows = work elements, columns = cycles)
or a vector for one element.  Normal time = mean observed * rating
percent / 100; standard time = normal * (1 + allowance fraction).
Required cycles per element use n = (1.96 * s / (0.05 * mean))^2
(95% confidence, +-5% precision), rounded up.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) \
                or np.iscomplexobj(a) or a.size == 0:
            raise EvalError(f"timestudy: {what} باید ماتریس حقیقی باشد")
        x = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(x)):
            raise EvalError(f"timestudy: {what} باید متناهی باشد")
        return x

    def timestudy(it, a):
        if len(a) not in (1, 2, 3):
            raise EvalError(
                "timestudy یک تا سه ورودی می‌خواهد: "
                "[standard, info] = timestudy(observed, ratingPct, "
                "allowance)")
        obs = mat(a[0], "زمان‌های مشاهده‌شده")
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        if obs.ndim != 2 or np.any(obs <= 0):
            raise EvalError(
                "timestudy: زمان مشاهده‌شده مثبت است؛ سطرها عنصر "
                "کار و ستون‌ها چرخه‌اند")
        n_el, n_cyc = obs.shape
        rating = mat(a[1], "نمرهٔ عملکرد").ravel() if len(a) >= 2 \
            else np.array([100.0])
        allowance = mat(a[2], "مجازها").ravel() if len(a) == 3 \
            else np.array([0.0])
        if rating.size == 1:
            rating = np.full(n_el, rating[0])
        if allowance.size == 1:
            allowance = np.full(n_el, allowance[0])
        if rating.size != n_el or allowance.size != n_el:
            raise EvalError(
                "timestudy: rating و allowance اسکالر یا به شمار "
                "عنصرها باشند")
        if np.any(rating <= 0) or np.any(allowance < 0):
            raise EvalError(
                "timestudy: نمرهٔ عملکرد مثبت و مجازها نامنفی است "
                "(100 یعنی عملکرد نرمال، مجازها کسری چون 0.15)")

        means = np.mean(obs, axis=1)
        stds = np.std(obs, axis=1, ddof=1) if n_cyc > 1 \
            else np.zeros(n_el)
        normal = means * rating / 100.0
        standard = normal * (1.0 + allowance)
        with np.errstate(divide="ignore", invalid="ignore"):
            required = np.ceil((1.96 * stds
                                / (0.05 * means)) ** 2)
        required = np.maximum(required, 1)
        fields = ["elementMeans", "elementStd", "normalTimes",
                  "standardTimes", "totalNormal", "totalStandard",
                  "cyclesObserved", "requiredCycles", "adequate"]
        row = {
            "elementMeans": means.reshape(1, -1),
            "elementStd": stds.reshape(1, -1),
            "normalTimes": normal.reshape(1, -1),
            "standardTimes": standard.reshape(1, -1),
            "totalNormal": num(np.sum(normal)),
            "totalStandard": num(np.sum(standard)),
            "cyclesObserved": num(n_cyc),
            "requiredCycles": required.reshape(1, -1),
            "adequate": H["logical_scalar"](
                bool(np.all(n_cyc >= required))),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(np.sum(standard)), info])

    return {"timestudy": (
        timestudy,
        "[standard, info] = timestudy(observed, ratingPct, allowance)\n"
        "مطالعهٔ زمان با کرنومتر: observed ماتریس زمان‌هاست (سطر عنصر "
        "کار، ستون چرخه) یا بردار یک عنصر. زمان نرمال = میانگین "
        "ضربدر ratingPct/100 و زمان استاندارد = نرمال ضربدر "
        "(1+allowance)؛ rating صد یعنی عملکرد نرمال و allowance کسر "
        "است (0.15 یعنی پانزده درصد) و هر دو اسکالر یا به شمار "
        "عنصرها می‌آیند. info زمان هر عنصر و شمار چرخهٔ لازم برای "
        "اطمینان 95 درصد و دقت پنج درصد را می‌دهد.\n"
        "مثال: [standard, info] = timestudy([10 12 11; 20 22 21], "
        "110, 0.1)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
