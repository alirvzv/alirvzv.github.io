"""Phase 549: oee -- overall equipment effectiveness.

Availability = operating / planned time, performance = ideal cycle
time * total count / operating time, quality = good / total count;
OEE is their product.  With calendar time given, TEEP = OEE *
planned / calendar (loading) is reported too.  Performance above
100% is flagged, never silently capped: it means the ideal cycle
time or the counts are wrong.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) or a.size != 1 \
                or np.iscomplexobj(a):
            raise EvalError(f"oee: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"oee: {what} باید متناهی باشد")
        return x

    def oee(it, a):
        if len(a) not in (5, 6):
            raise EvalError(
                "oee پنج یا شش ورودی می‌خواهد: [oeeVal, info] = "
                "oee(plannedMin, downtimeMin, idealCycleMin, "
                "totalCount, goodCount, calendarMin)")
        planned = scalar(a[0], "زمان برنامه‌ریزی‌شده")
        downtime = scalar(a[1], "زمان توقف")
        ideal = scalar(a[2], "زمان چرخهٔ ایده‌آل")
        total = scalar(a[3], "شمار کل تولید")
        good = scalar(a[4], "شمار سالم")
        calendar = scalar(a[5], "زمان تقویمی") if len(a) == 6 else None
        if planned <= 0 or ideal <= 0 or total <= 0:
            raise EvalError(
                "oee: زمان برنامه، چرخهٔ ایده‌آل و شمار کل مثبت‌اند")
        if not 0 <= downtime < planned:
            raise EvalError(
                "oee: زمان توقف میان صفر و زمان برنامه است")
        if not 0 <= good <= total:
            raise EvalError("oee: شمار سالم میان صفر و شمار کل است")
        if calendar is not None and calendar < planned:
            raise EvalError(
                "oee: زمان تقویمی از زمان برنامه کمتر نمی‌شود")

        operating = planned - downtime
        availability = operating / planned
        performance = ideal * total / operating
        quality = good / total
        value = availability * performance * quality
        loading = planned / calendar if calendar else float("nan")
        fields = ["availability", "performance", "quality", "oee",
                  "operatingMin", "fullyProductiveMin",
                  "availabilityLossMin", "performanceLossMin",
                  "qualityLossMin", "performanceOver100",
                  "loading", "teep"]
        row = {
            "availability": num(availability),
            "performance": num(performance),
            "quality": num(quality),
            "oee": num(value),
            "operatingMin": num(operating),
            "fullyProductiveMin": num(ideal * good),
            "availabilityLossMin": num(downtime),
            "performanceLossMin": num(operating - ideal * total),
            "qualityLossMin": num(ideal * (total - good)),
            "performanceOver100": H["logical_scalar"](
                performance > 1.0 + 1e-12),
            "loading": num(loading),
            "teep": num(value * loading if calendar
                        else float("nan")),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(value), info])

    return {"oee": (
        oee,
        "[oeeVal, info] = oee(plannedMin, downtimeMin, idealCycleMin, "
        "totalCount, goodCount, calendarMin)\n"
        "اثربخشی کلی تجهیزات: دسترسی = زمان کارکرد/زمان برنامه، "
        "کارایی = چرخهٔ ایده‌آل ضربدر شمار کل تقسیم بر زمان کارکرد، "
        "کیفیت = سالم/کل و OEE حاصل‌ضرب هر سه است. info هر سه عامل، "
        "تلفات هر عامل به دقیقه و با دادن calendarMin بارگذاری و "
        "TEEP را می‌دهد؛ کارایی بالای صددرصد پرچم می‌خورد و بریده "
        "نمی‌شود.\n"
        "مثال: [oeeVal, info] = oee(480, 60, 0.5, 760, 722, 1440)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
