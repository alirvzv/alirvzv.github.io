"""Phase 558: lighting -- lumen method illuminance and lamp count.

Average illuminance E = lamps * fluxPerLamp * CU * LLF / area
(lux, lumens, m^2), with coefficient of utilization CU and light
loss factor LLF.  With a target illuminance, the required lamp
count is rounded up; with watts per lamp, total power, power
density and lamp efficacy are reported for the glare/energy check
that must accompany any illuminance claim.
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
            raise EvalError(f"lighting: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"lighting: {what} باید متناهی باشد")
        return x

    def lighting(it, a):
        if len(a) not in (5, 6, 7):
            raise EvalError(
                "lighting پنج تا هفت ورودی می‌خواهد: "
                "[lux, info] = lighting(fluxPerLamp, lamps, areaM2, "
                "CU, LLF, targetLux, wattsPerLamp)")
        flux = scalar(a[0], "شار نوری هر چراغ")
        lamps = scalar(a[1], "شمار چراغ")
        area = scalar(a[2], "مساحت")
        cu = scalar(a[3], "ضریب بهره‌برداری CU")
        llf = scalar(a[4], "ضریب افت نور LLF")
        target = scalar(a[5], "روشنایی هدف") if len(a) >= 6 else None
        watts = scalar(a[6], "توان هر چراغ") if len(a) == 7 else None
        if flux <= 0 or area <= 0:
            raise EvalError("lighting: شار نوری و مساحت مثبت‌اند")
        if lamps < 0 or lamps != math.floor(lamps):
            raise EvalError("lighting: شمار چراغ صحیح نامنفی است")
        if not 0 < cu <= 1 or not 0 < llf <= 1:
            raise EvalError(
                "lighting: CU و LLF هر یک میان صفر و یک‌اند")
        if target is not None and target <= 0:
            raise EvalError("lighting: روشنایی هدف مثبت است")
        if watts is not None and watts <= 0:
            raise EvalError("lighting: توان هر چراغ مثبت است")

        per_lamp = flux * cu * llf / area
        lux = lamps * per_lamp
        required = math.ceil(target / per_lamp - 1e-12) \
            if target else float("nan")
        fields = ["illuminanceLux", "luxPerLamp", "requiredLamps",
                  "meetsTarget", "totalPowerW", "powerDensityWm2",
                  "efficacyLmW"]
        row = {
            "illuminanceLux": num(lux),
            "luxPerLamp": num(per_lamp),
            "requiredLamps": num(required),
            "meetsTarget": H["logical_scalar"](
                bool(target and lux >= target)),
            "totalPowerW": num(lamps * watts if watts
                               else float("nan")),
            "powerDensityWm2": num(lamps * watts / area if watts
                                   else float("nan")),
            "efficacyLmW": num(flux / watts if watts
                               else float("nan")),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(lux), info])

    return {"lighting": (
        lighting,
        "[lux, info] = lighting(fluxPerLamp, lamps, areaM2, CU, LLF, "
        "targetLux, wattsPerLamp)\n"
        "روشنایی با روش لومن: روشنایی میانگین "
        "E = lamps*flux*CU*LLF/area لوکس است (شار هر چراغ به لومن و "
        "مساحت به متر مربع). با targetLux شمار چراغ لازم گرد شده به "
        "بالا و با wattsPerLamp توان کل، چگالی توان و بهرهٔ نوری "
        "چراغ در info می‌آید؛ خیرگی و یکنواختی با این میانگین ثابت "
        "نمی‌شود و جداگانه وارسی می‌خواهد.\n"
        "مثال: [lux, info] = lighting(3000, 10, 50, 0.6, 0.8, 300, 30)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
