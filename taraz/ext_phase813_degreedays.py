"""Phase 813: degreedays -- heating/cooling/growing degree days.

degreedays(T, bases, building): T is either a vector of daily
mean temperatures or a matrix with rows [Tmin Tmax] (the daily
mean is their average).  bases = [heatingBase coolingBase],
default [18 24].  HDD = sum max(0, heatingBase - T), CDD = sum
max(0, T - coolingBase); growing degree days use base 10 capped
at 30.  Optional building = [UA_kW_per_K heatingEfficiency
coolingCOP] converts degree days to energy:
E = UA * 24 * DD / efficiency (kWh).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def degreedays(it, a):
        if not 1 <= len(a) <= 3:
            raise EvalError(
                "degreedays یک تا سه ورودی می‌خواهد: [daily, "
                "info] = degreedays(T, bases, building)")
        try:
            temp = np.asarray(H["as_array"](a[0]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("degreedays: T عددی است") from None
        if temp.size == 0 or not np.all(np.isfinite(temp)):
            raise EvalError("degreedays: T سری دمای روزانهٔ "
                            "متناهی است")
        if temp.ndim == 2 and temp.shape[1] == 2 \
                and temp.shape[0] > 1:
            if np.any(temp[:, 0] > temp[:, 1]):
                raise EvalError("degreedays: در هر سطر "
                                "[Tmin Tmax] باید Tmin <= Tmax "
                                "باشد")
            t_mean = temp.mean(axis=1)
        elif min(temp.shape) == 1:
            t_mean = temp.ravel()
        else:
            raise EvalError(
                "degreedays: T یا بردار دمای میانگین روزانه است "
                "یا ماتریس سطرهای [Tmin Tmax]")
        if len(t_mean) > 36600:
            raise EvalError("degreedays: سری بیش از ۱۰۰ سال "
                            "پذیرفته نیست")
        bases = np.array([18.0, 24.0])
        if len(a) >= 2:
            try:
                bases = np.asarray(H["as_array"](a[1]),
                                   dtype=float)
            except (EvalError, TypeError, ValueError):
                raise EvalError("degreedays: bases بردار عددی "
                                "است") from None
            if bases.size != 2 or min(bases.shape) != 1 \
                    or not np.all(np.isfinite(bases)):
                raise EvalError(
                    "degreedays: bases یعنی [دمای پایهٔ گرمایش، "
                    "دمای پایهٔ سرمایش]")
            bases = bases.ravel()
        if bases[0] > bases[1]:
            raise EvalError("degreedays: پایهٔ گرمایش نباید از "
                            "پایهٔ سرمایش بیشتر باشد")
        building = None
        if len(a) == 3:
            try:
                building = np.asarray(H["as_array"](a[2]),
                                      dtype=float)
            except (EvalError, TypeError, ValueError):
                raise EvalError("degreedays: building بردار "
                                "عددی است") from None
            if building.size != 3 or min(building.shape) != 1 \
                    or not np.all(np.isfinite(building)) \
                    or np.any(building.ravel() <= 0):
                raise EvalError(
                    "degreedays: building یعنی [UA kW/K، بازده "
                    "گرمایش، COP سرمایش] و هر سه مثبت‌اند")
            building = building.ravel()
        hdd_daily = np.maximum(0.0, bases[0] - t_mean)
        cdd_daily = np.maximum(0.0, t_mean - bases[1])
        gdd = float(np.sum(np.maximum(
            0.0, np.minimum(t_mean, 30.0) - 10.0)))
        total_hdd = float(hdd_daily.sum())
        total_cdd = float(cdd_daily.sum())
        heat_kwh = cool_kwh = 0.0
        if building is not None:
            ua, eff, cop = building
            heat_kwh = ua * 24.0 * total_hdd / eff
            cool_kwh = ua * 24.0 * total_cdd / cop
        daily = np.column_stack([hdd_daily, cdd_daily])
        row = {
            "totalHDD": num(total_hdd),
            "totalCDD": num(total_cdd),
            "growingDegreeDays": num(gdd),
            "meanTemp": num(t_mean.mean()),
            "days": num(len(t_mean)),
            "heatingEnergyKWh": num(heat_kwh),
            "coolingEnergyKWh": num(cool_kwh),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [daily, info])

    return {
        "degreedays": (
            degreedays,
            "[daily, info] = degreedays(T, bases, building)\n"
            "درجه‌روز اقلیمی: T یا بردار دمای میانگین روزانه است "
            "یا ماتریس سطرهای [Tmin Tmax] که میانگینشان گرفته "
            "می‌شود و bases یعنی [پایهٔ گرمایش، پایهٔ سرمایش] با "
            "پیش‌فرض [18 24]. درجه‌روز گرمایش مجموع "
            "max(0, پایه - T) و سرمایش مجموع max(0, T - پایه) "
            "است و درجه‌روز رشد با پایهٔ ۱۰ و سقف ۳۰ حساب "
            "می‌شود. building اختیاری یعنی [UA kW/K، بازده "
            "گرمایش، COP سرمایش] و انرژی را از UA*24*DD/بازده "
            "به kWh می‌دهد. daily ستون‌های [HDD CDD] روزانه و "
            "info جمع‌ها، دمای میانگین و انرژی‌ها را می‌دهد.\n"
            "مثال: [daily, info] = degreedays([10 18 24 30], "
            "[18 24], [2 0.9 3])",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
