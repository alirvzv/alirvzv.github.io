"""Phase 536: multi-product break-even (breakeven).

Weighted-average contribution margin over the sales mix gives the
total break-even volume; per-product volumes follow the mix.  A
target profit shifts the numerator, and an actual volume yields the
margin of safety and degree of operating leverage.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def vec(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"breakeven: {name} باید بردار عددی حقیقی "
                            "باشد")
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"breakeven: {name} باید بردار ناتهی باشد")
        flat = arr.ravel()
        if not np.all(np.isfinite(flat)):
            raise EvalError(f"breakeven: {name} نباید نامتناهی باشد")
        return flat

    def scalar(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size != 1:
            raise EvalError(f"breakeven: {name} باید اسکالر عددی حقیقی "
                            "باشد")
        x = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(x):
            raise EvalError(f"breakeven: {name} نباید نامتناهی باشد")
        return x

    def breakeven(it, a):
        if len(a) < 3:
            raise EvalError(
                "breakeven دست‌کم سه ورودی می‌خواهد: [units, info] = "
                "breakeven(fixedCost, prices, varCosts [, mix, "
                "'TargetProfit', p, 'ActualUnits', q])")
        fixed = scalar(a[0], "fixedCost (هزینهٔ ثابت)")
        prices = vec(a[1], "prices (قیمت هر محصول)")
        var_costs = vec(a[2], "varCosts (هزینهٔ متغیر واحد هر محصول)")
        if fixed < 0:
            raise EvalError("breakeven: هزینهٔ ثابت fixedCost نامنفی است")
        if len(prices) != len(var_costs):
            raise EvalError("breakeven: prices و varCosts باید هم‌طول "
                            "باشند")
        if np.any(prices <= 0) or np.any(var_costs < 0):
            raise EvalError("breakeven: قیمت‌ها مثبت و هزینه‌های متغیر "
                            "نامنفی‌اند")
        rest = list(a[3:])
        mix = None
        if rest and H["text_of"](rest[0]) is None:
            mix = vec(rest[0], "mix (ترکیب فروش)")
            rest = rest[1:]
        if len(rest) % 2:
            raise EvalError("breakeven: گزینه‌ها جفت نام-مقدارند: "
                            "'TargetProfit', 5000")
        opts = name_value("breakeven", rest,
                          ["TargetProfit", "ActualUnits"])
        k = len(prices)
        if mix is None:
            mix = np.full(k, 1.0 / k)
        if len(mix) != k:
            raise EvalError("breakeven: mix باید برای هر محصول یک سهم "
                            "داشته باشد")
        if np.any(mix < 0) or np.sum(mix) <= 0:
            raise EvalError("breakeven: سهم‌های mix نامنفی با مجموع "
                            "مثبت‌اند")
        mix = mix / np.sum(mix)
        target = scalar(opts["TargetProfit"], "TargetProfit (سود هدف)") \
            if "TargetProfit" in opts else 0.0
        actual = scalar(opts["ActualUnits"],
                        "ActualUnits (حجم فروش واقعی کل)") \
            if "ActualUnits" in opts else None
        if actual is not None and actual <= 0:
            raise EvalError("breakeven: ActualUnits باید مثبت باشد")
        cm = prices - var_costs
        weighted_cm = float(mix @ cm)
        if weighted_cm <= 0:
            raise EvalError("breakeven: حاشیهٔ مشارکت میانگین موزون "
                            "مثبت نیست؛ نقطهٔ سر‌به‌سر وجود ندارد")
        if fixed + target < 0:
            raise EvalError("breakeven: سود هدف TargetProfit از هزینهٔ "
                            "ثابت کمتر منفی نمی‌شود")
        total_units = (fixed + target) / weighted_cm
        units = mix * total_units
        revenue = float(units @ prices)
        if actual is not None:
            margin_safety = (actual - total_units) / actual \
                if target == 0 else float("nan")
            profit_actual = actual * weighted_cm - fixed
            dol = actual * weighted_cm / profit_actual \
                if profit_actual != 0 else float("inf")
        else:
            margin_safety = float("nan")
            profit_actual = float("nan")
            dol = float("nan")
        fields = ["totalUnits", "unitsCeil", "revenue",
                  "contributionMargins", "weightedCM", "mix",
                  "marginOfSafety", "profitAtActual",
                  "operatingLeverage"]
        row = {
            "totalUnits": np.array([[total_units]]),
            "unitsCeil": np.ceil(units).reshape(1, -1),
            "revenue": np.array([[revenue]]),
            "contributionMargins": cm.reshape(1, -1),
            "weightedCM": np.array([[weighted_cm]]),
            "mix": mix.reshape(1, -1),
            "marginOfSafety": np.array([[margin_safety]]),
            "profitAtActual": np.array([[profit_actual]]),
            "operatingLeverage": np.array([[dol]]),
        }
        return multi_out(it, [units.reshape(1, -1),
                              StructArray(fields, [[row]])])

    return {"breakeven": (
        breakeven,
        "[units, info] = breakeven(fixedCost, prices, varCosts "
        "[, mix, 'TargetProfit', p, 'ActualUnits', q])\n"
        "نقطهٔ سر‌به‌سر چندمحصولی: حاشیهٔ مشارکت هر محصول قیمت منهای "
        "هزینهٔ متغیر واحد است و با ترکیب فروش mix (سهم یا نسبت؛ "
        "پیش‌فرض برابر) میانگین موزون می‌شود؛ حجم کل سر‌به‌سر "
        "(هزینهٔ ثابت + سود هدف) بر آن میانگین است و units سهم هر "
        "محصول از آن حجم. info حجم کل، واحدهای گرد‌شده به بالا، "
        "درآمد سر‌به‌سر، حاشیه‌ها و با ActualUnits حاشیهٔ ایمنی و "
        "درجهٔ اهرم عملیاتی را دارد.\n"
        "مثال: [units, info] = breakeven(10000, [50 30], [30 18], "
        "[0.6 0.4])",
        (-1, 2), "مالی و اقتصادسنجی")}
