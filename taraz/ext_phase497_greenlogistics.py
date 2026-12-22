"""Phase 497: green logistics mode and shipment-size choice.

Annual demand D, holding h per unit-year.  Each transport mode row is
[fixedPerShipment, varPerUnit, leadDays, co2FixedKg, co2PerUnitKg]
over the given distance (per-unit figures already for the lane).
With carbon price pc per kg, mode m at shipment size Q costs

    (K_m + pc*e_m)*D/Q + h*Q/2 + (v_m + pc*u_m)*D
    + h*unitValue*D*leadDays/365        (pipeline holding)

so Q*_m = sqrt(2*D*(K_m + pc*e_m)/h): a carbon price enlarges
shipments on carbon-heavy modes and can flip the mode choice.  The
cheapest mode at the given carbon price, every mode's optimum, its
emissions, and the no-carbon-price winner are all reported.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def greenlogistics(it, a):
        if len(a) not in (4, 5):
            raise EvalError(
                "greenlogistics چهار یا پنج ورودی می‌خواهد: "
                "[mode, cost, info] = greenlogistics(D, h, modes, "
                "carbonPrice, unitValue)")
        try:
            modes = H["as_array"](a[2])
        except EvalError:
            raise EvalError("greenlogistics: modes باید ماتریس عددی باشد")
        if isinstance(modes, str) or modes.dtype == object:
            raise EvalError("greenlogistics: modes باید ماتریس عددی باشد")
        modes = np.asarray(modes, dtype=float)
        if modes.ndim != 2 or modes.shape[1] != 5 or modes.shape[0] == 0:
            raise EvalError(
                "greenlogistics: هر سطر modes پنج ستون دارد: هزینهٔ ثابت "
                "هر محموله، هزینهٔ هر واحد، زمان تأمین روز، CO2 ثابت و "
                "CO2 هر واحد")
        if not np.all(np.isfinite(modes)) or np.any(modes < 0):
            raise EvalError("greenlogistics: درایه‌های modes نامنفی‌اند")
        try:
            D = float(H["scalar"](a[0]))
            h = float(H["scalar"](a[1]))
            pc = float(H["scalar"](a[3]))
            value = float(H["scalar"](a[4])) if len(a) == 5 else 0.0
        except EvalError:
            raise EvalError(
                "greenlogistics: D و h و carbonPrice و unitValue "
                "اسکالرند") from None
        if not all(math.isfinite(v) for v in (D, h, pc, value)):
            raise EvalError("greenlogistics: ورودی‌ها متناهی‌اند")
        if D <= 0 or h <= 0:
            raise EvalError("greenlogistics: D و h باید مثبت باشند")
        if pc < 0 or value < 0:
            raise EvalError(
                "greenlogistics: carbonPrice و unitValue نامنفی‌اند")

        K, v, lead, e_fix, e_unit = (modes[:, j] for j in range(5))

        def evaluate(price):
            eff_fixed = K + price * e_fix
            q = np.sqrt(2.0 * D * eff_fixed / h)
            q = np.where(eff_fixed > 0, q, D)  # free shipments: daily lot
            ship = np.where(eff_fixed > 0,
                            eff_fixed * D / np.maximum(q, 1e-300), 0.0)
            total = (ship + h * q / 2.0 + (v + price * e_unit) * D
                     + h * value * D * lead / 365.0)
            emissions = e_fix * D / np.maximum(q, 1e-300) + e_unit * D
            return q, total, emissions

        q, total, emissions = evaluate(pc)
        q0, total0, emissions0 = evaluate(0.0)
        best = int(np.argmin(total))
        best0 = int(np.argmin(total0))
        info = H["StructArray"](
            ["Q", "costPerMode", "emissionsPerMode", "bestQ",
             "bestEmissions", "modeNoCarbonPrice", "emissionsNoCarbon",
             "co2Saved", "shipmentsPerYear"],
            [[{"Q": q.reshape(1, -1),
               "costPerMode": total.reshape(1, -1),
               "emissionsPerMode": emissions.reshape(1, -1),
               "bestQ": np.array([[float(q[best])]]),
               "bestEmissions": np.array([[float(emissions[best])]]),
               "modeNoCarbonPrice": np.array([[float(best0 + 1)]]),
               "emissionsNoCarbon": np.array([[
                   float(emissions0[best0])]]),
               "co2Saved": np.array([[
                   float(emissions0[best0] - emissions[best])]]),
               "shipmentsPerYear": np.array([[float(D / q[best])]])}]])
        return H["multi_out"](it, [np.array([[float(best + 1)]]),
                                   np.array([[float(total[best])]]), info])

    help_text = (
        "[mode, cost, info] = greenlogistics(D, h, modes, carbonPrice, "
        "unitValue)\n"
        "لجستیک سبز: انتخاب شیوهٔ حمل و اندازهٔ محموله با قیمت کربن. "
        "تقاضای سالانه D و هزینهٔ نگهداری h هر واحد در سال است؛ هر سطر "
        "modes یک شیوه است با ستون‌های هزینهٔ ثابت هر محموله، هزینهٔ هر "
        "واحد، زمان تأمین به روز، CO2 ثابت هر محموله و CO2 هر واحد "
        "(کیلوگرم، برای همین مسیر). با قیمت کربن carbonPrice هر "
        "کیلوگرم، اندازهٔ بهینهٔ محمولهٔ هر شیوه "
        "Q=sqrt(2*D*(K+carbonPrice*e)/h) است، پس قیمت کربن محمولهٔ "
        "شیوه‌های کربن‌سنگین را بزرگ‌تر می‌کند و می‌تواند انتخاب شیوه "
        "را برگرداند؛ نگهداری در راه با unitValue اختیاری حساب می‌شود. "
        "info اندازه و هزینه و انتشار هر شیوه، برندهٔ بدون قیمت کربن و "
        "CO2 صرفه‌جویی‌شده نسبت به آن را دارد. خروجی تکی شمارهٔ شیوهٔ "
        "برگزیده است (از 1).\n"
        "مثال: [mode, cost, info] = greenlogistics(10000, 2, "
        "[500 1 2 400 0.5; 100 1.4 1 50 0.1], 0.1, 20)")
    return {"greenlogistics": (greenlogistics, help_text, (-1, 3),
                               "جعبه‌ابزار مهندسی صنایع")}
