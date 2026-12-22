"""Phase 560: humanerror -- THERP / SPAR-H human error probability.

Nominal HEP adjusted by performance-shaping-factor multipliers with
the SPAR-H correction HEP = base*prod / (base*(prod-1) + 1), which
keeps the result below 1 however large the product.  The optional
THERP dependency level gives the conditional HEP of a second task
given the first failed: none p, low (1+19p)/20, moderate (1+6p)/7,
high (1+p)/2, complete 1.  An optional error factor EF bounds the
adjusted HEP as [HEP/EF, min(1, HEP*EF)].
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
                f"humanerror: {what} باید بردار حقیقی باشد")
        x = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError(f"humanerror: {what} باید متناهی باشد")
        return x

    def humanerror(it, a):
        if len(a) not in (2, 3, 4):
            raise EvalError(
                "humanerror دو تا چهار ورودی می‌خواهد: "
                "[hep, info] = humanerror(baseHEP, psfMultipliers, "
                "dependency, errorFactor)")
        base_v = vec(a[0], "احتمال خطای پایه")
        if base_v.size != 1:
            raise EvalError("humanerror: احتمال خطای پایه اسکالر است")
        base = float(base_v[0])
        psf = vec(a[1], "ضریب‌های PSF")
        dependency = "none"
        if len(a) >= 3:
            t = H["text_of"](a[2])
            if t is None or t.strip().lower() not in (
                    "none", "low", "moderate", "high", "complete"):
                raise EvalError(
                    "humanerror: dependency یکی از 'none' و 'low' و "
                    "'moderate' و 'high' و 'complete' است")
            dependency = t.strip().lower()
        ef = None
        if len(a) == 4:
            ef_v = vec(a[3], "ضریب خطا")
            if ef_v.size != 1:
                raise EvalError("humanerror: ضریب خطا اسکالر است")
            ef = float(ef_v[0])
        if not 0 < base < 1:
            raise EvalError(
                "humanerror: احتمال خطای پایه میان صفر و یک است")
        if np.any(psf <= 0):
            raise EvalError("humanerror: ضریب‌های PSF مثبت‌اند")
        if ef is not None and ef < 1:
            raise EvalError(
                "humanerror: ضریب خطا دست‌کم یک است")

        product = float(np.prod(psf))
        hep = base * product / (base * (product - 1.0) + 1.0)
        conditional = {
            "none": hep,
            "low": (1.0 + 19.0 * hep) / 20.0,
            "moderate": (1.0 + 6.0 * hep) / 7.0,
            "high": (1.0 + hep) / 2.0,
            "complete": 1.0,
        }[dependency]
        fields = ["nominalHEP", "psfProduct", "adjustedHEP",
                  "conditionalHEP", "reliability", "lowerBound",
                  "upperBound"]
        row = {
            "nominalHEP": num(base),
            "psfProduct": num(product),
            "adjustedHEP": num(hep),
            "conditionalHEP": num(conditional),
            "reliability": num(1.0 - conditional),
            "lowerBound": num(hep / ef if ef else float("nan")),
            "upperBound": num(min(1.0, hep * ef) if ef
                              else float("nan")),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(conditional), info])

    return {"humanerror": (
        humanerror,
        "[hep, info] = humanerror(baseHEP, psfMultipliers, "
        "dependency, errorFactor)\n"
        "خطای انسانی THERP و SPAR-H: احتمال خطای پایه با ضریب‌های "
        "عوامل شکل‌دهندهٔ عملکرد PSF و اصلاح SPAR-H یعنی "
        "HEP = base*prod/(base*(prod-1)+1) تعدیل می‌شود تا از یک "
        "نگذرد. dependency سطح وابستگی THERP برای وظیفهٔ دوم پس از "
        "شکست نخست است ('none' و 'low' و 'moderate' و 'high' و "
        "'complete') و hep خروجی همین احتمال شرطی است؛ info احتمال "
        "تعدیل‌شده، قابلیت اطمینان و با errorFactor کران‌های "
        "HEP/EF تا HEP*EF را می‌دهد.\n"
        "مثال: [hep, info] = humanerror(0.01, [2 3], 'moderate', 3)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
