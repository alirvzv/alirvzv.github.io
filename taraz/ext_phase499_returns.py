"""Phase 499: reverse-logistics disposition optimisation.

Returned volume splits into quality grades (gradeFrac); each grade
can be sent to disposition options (refurbish, resell, parts, scrap,
...) earning netValue(grade, option) per unit, subject to option
capacities.  Maximising total recovered value is a transportation LP
solved exactly with HiGHS.  Infeasibility (total capacity below the
return volume) is a Persian EvalError, never a silent shortfall.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def returns(it, a):
        if len(a) != 4:
            raise EvalError(
                "returns چهار ورودی می‌خواهد: [alloc, value, info] = "
                "returns(volume, gradeFrac, netValue, capacity)")
        try:
            frac = H["as_array"](a[1])
            net = H["as_array"](a[2])
            cap = H["as_array"](a[3])
        except EvalError:
            raise EvalError(
                "returns: gradeFrac و netValue و capacity عددی‌اند") from None
        for nm, v in (("gradeFrac", frac), ("netValue", net),
                      ("capacity", cap)):
            if isinstance(v, str) or v.dtype == object:
                raise EvalError(f"returns: {nm} باید عددی باشد")
        frac = np.asarray(frac, dtype=float)
        net = np.asarray(net, dtype=float)
        cap = np.asarray(cap, dtype=float)
        if frac.ndim != 2 or frac.size == 0 or min(frac.shape) != 1:
            raise EvalError("returns: gradeFrac بردار ناتهی می‌خواهد")
        frac = frac.ravel()
        if cap.ndim != 2 or cap.size == 0 or min(cap.shape) != 1:
            raise EvalError("returns: capacity بردار ناتهی می‌خواهد")
        cap = cap.ravel()
        if net.ndim != 2 or net.shape != (frac.size, cap.size):
            raise EvalError(
                "returns: netValue ماتریس درجه در گزینه است")
        try:
            volume = float(H["scalar"](a[0]))
        except EvalError:
            raise EvalError("returns: volume باید اسکالر باشد") from None
        if not math.isfinite(volume) or volume < 0:
            raise EvalError("returns: volume حجم برگشتی و نامنفی است")
        if not np.all(np.isfinite(frac)) or np.any(frac < 0):
            raise EvalError("returns: سهم درجه‌ها نامنفی‌اند")
        if abs(frac.sum() - 1.0) > 1e-9:
            raise EvalError("returns: مجموع gradeFrac باید یک باشد")
        if not np.all(np.isfinite(net)):
            raise EvalError("returns: netValue متناهی است")
        if np.any(cap < 0) or np.any(np.isnan(cap)):
            raise EvalError("returns: capacity نامنفی است")
        supply = volume * frac
        if cap.sum() < volume - 1e-9:
            raise EvalError(
                "returns: مجموع ظرفیت گزینه‌ها از حجم برگشتی کمتر است؛ "
                "همهٔ برگشتی‌ها جایی برای رفتن ندارند")

        from scipy.optimize import linprog
        ng, no = net.shape
        # Variables x(g,o) row-major; equality per grade, cap per option.
        c = -net.ravel()
        a_eq = np.zeros((ng, ng * no))
        for g in range(ng):
            a_eq[g, g * no:(g + 1) * no] = 1.0
        a_ub = np.zeros((no, ng * no))
        for o in range(no):
            a_ub[o, o::no] = 1.0
        cap_ub = np.where(np.isinf(cap), None, cap)
        res = linprog(c, A_ub=a_ub,
                      b_ub=np.where(np.isinf(cap), 1e18, cap),
                      A_eq=a_eq, b_eq=supply,
                      bounds=[(0, None)] * (ng * no), method="highs")
        if not res.success:
            raise EvalError(
                "returns: بهینه‌سازی تخصیص برگشتی‌ها ناموفق بود")
        alloc = np.maximum(res.x.reshape(ng, no), 0.0)
        value = float(np.sum(alloc * net))
        used = alloc.sum(axis=0)
        util = np.where(np.isinf(cap), 0.0,
                        used / np.maximum(cap, 1e-300))
        info = H["StructArray"](
            ["optionVolume", "utilisation", "avgValuePerUnit",
             "gradeVolume", "recoveryShare"],
            [[{"optionVolume": used.reshape(1, -1),
               "utilisation": util.reshape(1, -1),
               "avgValuePerUnit": np.array([[
                   value / volume if volume > 0 else 0.0]]),
               "gradeVolume": supply.reshape(1, -1),
               "recoveryShare": (used / volume if volume > 0
                                 else used).reshape(1, -1)}]])
        return H["multi_out"](it, [alloc, np.array([[value]]), info])

    help_text = (
        "[alloc, value, info] = returns(volume, gradeFrac, netValue, "
        "capacity)\n"
        "لجستیک معکوس: حجم برگشتی volume میان درجه‌های کیفیت با سهم "
        "gradeFrac تقسیم می‌شود و هر درجه به گزینه‌های تعیین تکلیف "
        "(بازسازی، فروش دوباره، قطعه، اسقاط و مانند آن) می‌رود که هر "
        "واحدش netValue(grade, option) ارزش خالص دارد و هر گزینه "
        "capacity ظرفیت دارد. بیشینه‌کردن ارزش بازیافتهٔ کل یک برنامهٔ "
        "خطی حمل‌ونقل است و دقیق با HiGHS حل می‌شود؛ اگر مجموع ظرفیت از "
        "حجم برگشتی کمتر باشد خطای فارسی می‌دهد، نه کسری خاموش. "
        "alloc(g,o) واحدهای درجهٔ g به گزینهٔ o است و info حجم و "
        "بهره‌برداری هر گزینه و ارزش میانگین هر واحد را دارد. خروجی "
        "تکی همان alloc است.\n"
        "مثال: [alloc, value, info] = returns(1000, [0.6 0.4], "
        "[50 20 0; 10 15 0], [400 500 1000])")
    return {"returns": (returns, help_text, (4, 3),
                        "جعبه‌ابزار مهندسی صنایع")}
